"""Evaluate one highest-confidence YOLO box center per common scored frame."""
from pathlib import Path
import argparse
import csv
import json
from yolo_point_metrics import score_rows, select_validation_threshold


def predict_rows(model, dataset, split, imgsz=1280, batch=4):
    dataset = Path(dataset)
    with (dataset/'frame_manifest.csv').open(newline='', encoding='utf-8') as file:
        frames = [r for r in csv.DictReader(file)
                  if r['split'] == split and r['comparison_eligible'] == 'True']
    paths = [str(dataset/r['image_relative']) for r in frames]
    # A list loader processes lists in a single batch in some Ultralytics versions.
    # Explicit chunks bound inference memory independently of loader semantics.
    rows = []
    for start in range(0, len(frames), batch):
        results = model.predict(source=paths[start:start+batch], imgsz=imgsz, batch=batch,
                                conf=.001, iou=.7, max_det=20, device=0,
                                quantize=16, augment=False, verbose=False, save=False)
        if len(results) != len(frames[start:start+batch]):
            raise RuntimeError('Prediction count mismatch')
        for frame, result in zip(frames[start:start+batch], results):
            if Path(result.path).name != Path(frame['image_relative']).name:
                raise RuntimeError('Prediction order mismatch')
            width, height = float(frame['width']), float(frame['height'])
            if tuple(result.orig_shape) != (int(height), int(width)):
                raise RuntimeError('Original image dimensions differ from labels')
            px = py = None
            confidence = 0.0
            if result.boxes is not None and len(result.boxes):
                index = result.boxes.conf.argmax().item()
                confidence = float(result.boxes.conf[index].item())
                box = result.boxes.xyxy[index].detach().cpu().tolist()
                px, py = (box[0]+box[2])/2/width*512, (box[1]+box[3])/2/height*288
            positive = frame['status'] in {'visible', 'blurred_visible'}
            rows.append(dict(video=frame['video'], rally=frame['rally'], frame_id=int(frame['frame_id']),
                             status=frame['status'], image_relative=frame['image_relative'],
                             gt_x=float(frame['center_x'])/width*512 if positive else None,
                             gt_y=float(frame['center_y'])/height*288 if positive else None,
                             confidence=confidence, pred_x=px, pred_y=py))
        if start % (batch*100) == 0:
            print(f'Point evaluation {split}: {len(rows)}/{len(frames)}', flush=True)
    return rows


def evaluate(checkpoint, dataset, split, destination, threshold=None, imgsz=1280, batch=4):
    if split == 'test' and threshold is None:
        raise ValueError('Test requires a frozen validation threshold')
    from ultralytics import YOLO
    model = YOLO(str(checkpoint))
    rows = predict_rows(model, dataset, split, imgsz, batch)
    metrics = (select_validation_threshold(rows) if threshold is None
               else score_rows(rows, threshold))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination/f'{split}_points.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(split=split, checkpoint=str(checkpoint), imgsz=imgsz, batch=batch,
                  confidence_floor=.001, selected=metrics, at_05=score_rows(rows, .5),
                  threshold_source='validation' if split=='val' else 'frozen_validation',
                  protocol='highest-confidence box center; common causal-window frames; wrong-location=FP+FN')
    (destination/f'{split}_point_metrics.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--dataset', default='/content/tennis_yolo')
    parser.add_argument('--split', choices=['val','test'], required=True)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--batch', type=int, default=4)
    args = vars(parser.parse_args())
    evaluate(**args)
