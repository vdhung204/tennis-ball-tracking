"""Point metrics shared by validation threshold selection and frozen test scoring.

A wrong-location positive detection contributes both FP and FN. Coordinates
must already be expressed at 512 x 288; the distance tolerance is five pixels.
"""
import math


def score_rows(rows, threshold, tolerance=5.0):
    tp = fp = fn = tn = 0
    for row in rows:
        positive = row['status'] in {'visible', 'blurred_visible'}
        if not positive and row['status'] not in {'fully_occluded', 'out_of_frame'}:
            raise ValueError('Uncertain/unreviewed targets cannot be scored')
        detected = (row['pred_x'] is not None and row['pred_y'] is not None
                    and row['confidence'] >= threshold)
        if positive:
            correct = (detected and math.hypot(row['pred_x'] - row['gt_x'],
                                              row['pred_y'] - row['gt_y']) <= tolerance)
            tp += int(correct)
            fp += int(detected and not correct)
            fn += int(not correct)
        else:
            fp += int(detected)
            tn += int(not detected)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return dict(threshold=float(threshold), tolerance_px=tolerance, tp=tp, fp=fp,
                fn=fn, tn=tn, precision=precision, recall=recall, f1=f1, frames=len(rows))


def select_validation_threshold(rows, tolerance=5.0):
    """Exact O(n log n) sweep; tied confidence values are activated together.

    Retain the higher threshold when F1 ties. Only validation rows belong here.
    """
    positive_count = sum(r['status'] in {'visible', 'blurred_visible'} for r in rows)
    for row in rows:
        if row['status'] not in {'visible', 'blurred_visible', 'fully_occluded', 'out_of_frame'}:
            raise ValueError('Uncertain/unreviewed targets cannot be scored')
    detections = sorted((r for r in rows if r['pred_x'] is not None and r['pred_y'] is not None),
                        key=lambda r: r['confidence'], reverse=True)
    threshold = math.nextafter(detections[0]['confidence'], math.inf) if detections else 1.0
    best = score_rows(rows, threshold, tolerance)
    best_f1 = best['f1']
    tp = fp = 0
    i = 0
    while i < len(detections):
        confidence = detections[i]['confidence']
        j = i
        while j < len(detections) and detections[j]['confidence'] == confidence:
            r = detections[j]
            correct = (r['status'] in {'visible', 'blurred_visible'} and
                       math.hypot(r['pred_x']-r['gt_x'], r['pred_y']-r['gt_y']) <= tolerance)
            tp += int(correct)
            fp += int(not correct)
            j += 1
        fn = positive_count-tp
        value = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0
        if value > best_f1:
            best_f1, threshold = value, confidence
        i = j
    return score_rows(rows, threshold, tolerance)
