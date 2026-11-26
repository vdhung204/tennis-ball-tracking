"""Validation selection and frozen test scoring with the existing association."""
from pathlib import Path
import itertools,json,sys
sys.path.insert(0,'/content/yolo_workspace')
from evaluate_temporal_candidates import point_rows,raw_points
from temporal_ball_tracker import associate,fill_short_gaps
from yolo_point_metrics import score_rows,select_validation_threshold

IDENTITY=['sha256','imgsz','batch','annotation_sha256']
HEATMAP_SEARCH_VERSION='shared_floors_and_raw_threshold_anchors_v2'

def read(cache):
    frames=[json.loads(line) for line in Path(cache).read_text().splitlines()]
    splits={f['split'] for f in frames};assert len(splits)==1
    split=splits.pop();assert split in {'val','test'}
    actual=(sum(f['comparison_eligible'] for f in frames),sum(f['comparison_eligible'] and f['gt_x'] is not None for f in frames))
    assert actual=={'val':(4602,4305),'test':(4673,3999)}[split],actual
    metadata=json.loads(Path(cache).with_suffix('.metadata.json').read_text())
    assert metadata['split']==split
    return frames,metadata,split

def persist(destination,split,frames,points,raw_metrics,selected,configuration):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    measured=[dict(p,pred_x=None,pred_y=None,confidence=0.) if p['point_type']=='interpolated' else p for p in points]
    report=dict(split=split,raw=raw_metrics,tracked=selected,
        tracked_measured_only=score_rows(point_rows(frames,measured),0.),
        interpolated_frames=sum(p['point_type']=='interpolated' for p in point_rows(frames,points)),
        method=configuration['method'],parameters=configuration['parameters'],max_gap=configuration['max_gap'])
    (destination/f'{split}_tracking_metrics.json').write_text(json.dumps(report,indent=2))
    (destination/f'{split}_tracking_points.json').write_text(json.dumps(points))
    return report

def fit(cache,destination,heatmap=False):
    frames,metadata,split=read(cache);assert split=='val','Select parameters using validation only'
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    raw_selected=select_validation_threshold(point_rows(frames,raw_points(frames,0.)))
    raw=raw_points(frames,raw_selected['threshold']);best_points=raw;best=raw_selected
    configuration=dict(method='raw',raw_threshold=raw_selected['threshold'],parameters=None,max_gap=0)
    # min_conf sets a log-emission reference, rather than filtering candidates.
    # Include the shared floors so legitimate accelerations can outweigh a
    # missing state, as well as each heatmap's validation-threshold anchors.
    confidence_grid=[.02,.06,.12]
    if heatmap:confidence_grid += [raw_selected['threshold']*factor for factor in [.5,.8,1.]]
    confidence_grid=sorted({max(.001,float(c)) for c in confidence_grid})
    trials=len(confidence_grid)*2*3
    search=[]
    for index,(confidence,acceleration,motion) in enumerate(itertools.product(confidence_grid,[.2,.6],[0.,.8,1.6]),1):
        parameters=dict(min_conf=confidence,acceleration_weight=acceleration,motion_weight=motion,color_weight=.4)
        points=associate(frames,**parameters);metrics=score_rows(point_rows(frames,points),0.)
        for gap,candidate in [(0,points),(2,fill_short_gaps(points,max_gap=2))]:
            result=metrics if gap==0 else score_rows(point_rows(frames,candidate),0.)
            eligible=True;estimated=0;estimated_precision=None
            if gap:
                estimated=sum(p['point_type']=='interpolated' for p in point_rows(frames,candidate))
                estimated_precision=(result['tp']-metrics['tp'])/estimated if estimated else 0.
                eligible=estimated>=20 and estimated_precision>=.8
            search.append(dict(parameters=parameters,max_gap=gap,deployment_eligible=eligible,
                estimated_points=estimated,estimated_precision=estimated_precision,**result))
            if eligible and result['f1']>best['f1']+.00001 and result['recall']>=raw_selected['recall']:
                best=result;best_points=candidate
                configuration=dict(method='temporal',raw_threshold=raw_selected['threshold'],parameters=parameters,max_gap=gap)
        print('VALIDATION_ASSOCIATION',index,'/',trials,'best_f1',best['f1'],flush=True)
    configuration.update(validation_selected=best,validation_raw=raw_selected,selection_split='val',
        input_cache=str(cache),cache_metadata=metadata,confidence_grid=confidence_grid,
        confidence_calibration='shared floors [.02,.06,.12] plus validation raw threshold times [.5,.8,1.]' if heatmap else 'fixed YOLO grid [.02,.06,.12]',
        search_version=HEATMAP_SEARCH_VERSION if heatmap else 'fixed_yolo_grid_v1',
        interpolation_policy=dict(minimum_validation_examples=20,minimum_validation_precision=.8))
    (destination/'tracker_selection.json').write_text(json.dumps(configuration,indent=2))
    (destination/'validation_search.json').write_text(json.dumps(search,indent=2))
    return persist(destination,split,frames,best_points,raw_selected,best,configuration)

def apply(cache,destination,selection):
    frames,metadata,split=read(cache)
    frozen=json.loads(Path(selection).read_text());assert frozen['selection_split']=='val'
    for key in IDENTITY:assert metadata[key]==frozen['cache_metadata'][key],f'Frozen identity mismatch: {key}'
    raw=raw_points(frames,frozen['raw_threshold'])
    raw_metrics=score_rows(point_rows(frames,raw),frozen['raw_threshold'])
    points=raw if frozen['method']=='raw' else associate(frames,**frozen['parameters'])
    if frozen['method']!='raw' and frozen['max_gap']:points=fill_short_gaps(points,max_gap=frozen['max_gap'])
    return persist(destination,split,frames,points,raw_metrics,score_rows(point_rows(frames,points),0.),frozen)
