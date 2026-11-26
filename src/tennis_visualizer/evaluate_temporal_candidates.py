"""Select association parameters on validation; apply them unchanged to test."""
from pathlib import Path
import argparse
import csv
import itertools
import json
import math
import time
from temporal_ball_tracker import associate,fill_short_gaps
from yolo_point_metrics import score_rows,select_validation_threshold


def point_rows(frames,points):
    lookup={(p['video'],p['rally'],p['frame_id']):p for p in points}
    rows=[]
    for frame in frames:
        if not frame['comparison_eligible']:continue
        row=dict(frame)
        row.pop('candidates')
        row.update(lookup[(frame['video'],frame['rally'],frame['frame_id'])])
        rows.append(row)
    return rows


def raw_points(frames,threshold):
    points=[]
    for frame in frames:
        candidate=max(frame['candidates'],key=lambda c:c['confidence'],default=None)
        detected=candidate is not None and candidate['confidence']>=threshold
        points.append(dict(video=frame['video'],rally=frame['rally'],frame_id=frame['frame_id'],
                           pred_x=candidate['x'] if detected else None,pred_y=candidate['y'] if detected else None,
                           confidence=candidate['confidence'] if detected else 0.,
                           point_type='measured' if detected else 'missing',candidate_rank=1 if detected else None))
    return points


def oracle(frames):
    positives=[r for r in frames if r['comparison_eligible'] and r['gt_x'] is not None]
    return {str(k):sum(any(math.hypot(c['x']-r['gt_x'],c['y']-r['gt_y'])<=5
                          for c in sorted(r['candidates'],key=lambda c:c['confidence'],reverse=True)[:k])
                       for r in positives)/len(positives) for k in [1,3,5,10,20]}


def evaluate(cache,destination,selection=None):
    frames=[json.loads(line) for line in Path(cache).read_text().splitlines()]
    splits={f['split'] for f in frames}
    if len(splits)!=1:raise ValueError('One split per candidate cache is required')
    split=splits.pop()
    if split=='test' and selection is None:raise ValueError('Freeze validation configuration before scoring test')
    expected={'val':(4602,4305),'test':(4673,3999)}
    actual=(sum(f['comparison_eligible'] for f in frames),sum(f['comparison_eligible'] and f['gt_x'] is not None for f in frames))
    if actual!=expected[split]:raise ValueError(f'Unexpected scored-frame mask: {actual}')
    if selection is not None:
        frozen=json.loads(Path(selection).read_text())
        metadata=json.loads(Path(cache).with_suffix('.metadata.json').read_text())
        for key in ['sha256','imgsz','batch','annotation_sha256']:
            if metadata[key]!=frozen['cache_metadata'][key]:raise ValueError(f'Frozen configuration mismatch: {key}')
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    raw_all=raw_points(frames,0.)
    raw_selected=(select_validation_threshold(point_rows(frames,raw_all)) if selection is None
                  else score_rows(point_rows(frames,raw_all),json.loads(Path(selection).read_text())['raw_threshold']))
    raw=raw_points(frames,raw_selected['threshold'])
    raw_metrics=score_rows(point_rows(frames,raw),raw_selected['threshold'])
    comparison=[dict(method='raw',**raw_metrics)]
    if selection is None:
        print('VALIDATION ORACLE RECALL:',json.dumps(oracle(frames)),flush=True)
        best=raw_metrics
        best_points=raw
        configuration=dict(method='raw',raw_threshold=raw_selected['threshold'],parameters=None,max_gap=0)
        for index,(confidence,acceleration,motion) in enumerate(itertools.product([.02,.06,.12],[.2,.6],[0.,.8,1.6])):
            params=dict(min_conf=confidence,acceleration_weight=acceleration,motion_weight=motion,color_weight=.4)
            points=associate(frames,**params)
            metrics=score_rows(point_rows(frames,points),0.)
            comparison.append(dict(method=f'temporal_{index}',parameters=params,max_gap=0,**metrics))
            options=[(0,points,metrics)]
            interpolated=fill_short_gaps(points,max_gap=2)
            options.append((2,interpolated,score_rows(point_rows(frames,interpolated),0.)))
            for gap,candidate,candidate_metrics in options:
                interpolation_eligible=True
                if gap:
                    estimated=sum(p['point_type']=='interpolated' for p in point_rows(frames,candidate))
                    correct_estimated=candidate_metrics['tp']-metrics['tp']
                    estimated_precision=correct_estimated/estimated if estimated else 0.
                    interpolation_eligible=estimated>=20 and estimated_precision>=.8
                    comparison.append(dict(method=f'temporal_{index}_gap2',parameters=params,max_gap=gap,
                        estimated_points=estimated,correct_estimated=correct_estimated,
                        estimated_precision=estimated_precision,deployment_eligible=interpolation_eligible,**candidate_metrics))
                # The user's priority includes missed balls: do not select a
                # higher-F1 configuration that reduces recall below the raw baseline.
                if interpolation_eligible and candidate_metrics['f1']>best['f1']+.00001 and candidate_metrics['recall']>=raw_metrics['recall']:
                    best,best_points=candidate_metrics,candidate
                    configuration=dict(method='temporal',raw_threshold=raw_selected['threshold'],parameters=params,max_gap=gap)
            print('VALIDATION TRACKER',index+1,'/18',json.dumps(metrics),'best_f1',best['f1'],flush=True)
        configuration.update(validation_selected=best,validation_raw=raw_metrics,
                             interpolation_policy=dict(minimum_validation_examples=20,minimum_validation_precision=.8),
                             oracle_recall=oracle(frames),selection_split='val',
                             input_cache=str(cache),cache_metadata=json.loads(Path(cache).with_suffix('.metadata.json').read_text()))
        (destination/'tracker_selection.json').write_text(json.dumps(configuration,indent=2))
        points=best_points
    else:
        configuration=json.loads(Path(selection).read_text())
        if configuration['method']=='raw':points=raw
        else:
            points=associate(frames,**configuration['parameters'])
            if configuration['max_gap']:points=fill_short_gaps(points,max_gap=configuration['max_gap'])
        best=score_rows(point_rows(frames,points),0.)
    rows=point_rows(frames,points)
    measured=[dict(p) if p['point_type']!='interpolated' else dict(p,pred_x=None,pred_y=None,confidence=0.) for p in points]
    report=dict(split=split,raw=raw_metrics,tracked=best,
                tracked_measured_only=score_rows(point_rows(frames,measured),0.),
                interpolated_frames=sum(p['point_type']=='interpolated' for p in rows),
                method=configuration['method'],parameters=configuration['parameters'],max_gap=configuration['max_gap'])
    (destination/f'{split}_tracking_metrics.json').write_text(json.dumps(report,indent=2))
    (destination/f'{split}_tracking_points.json').write_text(json.dumps(points))
    with (destination/f'{split}_scored_points.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (destination/'validation_search.json').write_text(json.dumps(comparison,indent=2))
    print('TRACKING EVALUATION COMPLETE',json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',required=True)
    parser.add_argument('--destination',required=True)
    parser.add_argument('--selection')
    evaluate(**vars(parser.parse_args()))
