"""Recount frozen test outputs without inference or parameter selection.

Presence confusion matrices count each eligible frame once. Localization errors
are reported separately and still contribute both FP and FN to point metrics.
"""
from collections import Counter
from pathlib import Path
import csv
import json
import math
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TRUTH = 'log/baselines/yolo_run_01/reports/test_scored_points.csv'
CONFIGURATIONS = [
    ('cnn_prior', 'CNN baseline'),
    ('cnn_finetuned', 'CNN được chọn'),
    ('tracknet_prior', 'TrackNetV2 giữ baseline'),
    ('yolo_prior', 'YOLO11s baseline'),
    ('yolo_epoch02', 'YOLO11s được chọn'),
]


def key(row):
    return row['video'], row['rally'], int(row['frame_id'])


def recount():
    with (ROOT / TRUTH).open(encoding='utf-8', newline='') as handle:
        truth = list(csv.DictReader(handle))
    assert len(truth) == len({key(row) for row in truth}) == 4673
    assert all(row['split'] == 'test' and row['comparison_eligible'] == 'True'
               for row in truth)
    positive = {'visible', 'blurred_visible'}
    negative = {'fully_occluded', 'out_of_frame'}
    assert all(row['status'] in positive | negative for row in truth)
    assert sum(row['status'] in positive for row in truth) == 3999
    sys.path.insert(0, str(ROOT / 'src/tennis_visualizer'))
    from yolo_point_metrics import score_rows

    results = []
    for tag, label in CONFIGURATIONS:
        folder = ROOT / 'log/phase3/reports/test' / tag
        points = json.loads((folder / 'test_tracking_points.json').read_text())
        lookup = {key(row): row for row in points}
        assert len(lookup) == len(points), f'Duplicate frame in {tag}'
        report = json.loads((folder / 'test_tracking_metrics.json').read_text())
        saved = report['tracked']
        assert report['max_gap'] == report['interpolated_frames'] == 0
        counts = Counter(dict(correct_location=0, wrong_location=0,
                              missed_positive=0, false_alarm=0, true_negative=0))
        scoring_rows = []
        for target in truth:
            point = lookup[key(target)]
            assert (point['pred_x'] is None) == (point['pred_y'] is None)
            detected = (point['pred_x'] is not None
                        and point['confidence'] >= saved['threshold'])
            is_positive = target['status'] in positive
            if is_positive and detected:
                distance = math.hypot(point['pred_x'] - float(target['gt_x']),
                                      point['pred_y'] - float(target['gt_y']))
                category = 'correct_location' if distance <= 5.0 else 'wrong_location'
            elif is_positive:
                category = 'missed_positive'
            else:
                category = 'false_alarm' if detected else 'true_negative'
            counts[category] += 1
            scoring_rows.append(dict(status=target['status'],
                                     gt_x=float(target['gt_x']) if is_positive else None,
                                     gt_y=float(target['gt_y']) if is_positive else None,
                                     **{name: point[name] for name in
                                        ('pred_x', 'pred_y', 'confidence')}))
        actual = score_rows(scoring_rows, saved['threshold'], tolerance=5.0)
        for name in ('tp', 'fp', 'fn', 'tn', 'frames'):
            assert actual[name] == saved[name], (tag, name, actual[name], saved[name])
        for name in ('precision', 'recall', 'f1'):
            assert math.isclose(actual[name], saved[name], abs_tol=1e-12)
        assert sum(counts.values()) == 4673
        assert counts['correct_location'] + counts['wrong_location'] + counts['missed_positive'] == 3999
        assert counts['false_alarm'] + counts['true_negative'] == 674
        assert counts['correct_location'] == actual['tp']
        assert counts['wrong_location'] + counts['false_alarm'] == actual['fp']
        assert counts['wrong_location'] + counts['missed_positive'] == actual['fn']
        presence = [[counts['correct_location'] + counts['wrong_location'],
                     counts['missed_positive']],
                    [counts['false_alarm'], counts['true_negative']]]
        results.append(dict(tag=tag, label=label, method=report['method'],
                            frames=4673, positive_frames=3999, negative_frames=674,
                            **counts, presence_matrix=presence, point_metrics=actual))
    return results


def matrix_figure(results, tags, path):
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.8), layout='constrained')
    by_tag = {row['tag']: row for row in results}
    for ax, tag in zip(axes, tags):
        row = by_tag[tag]
        matrix = np.array(row['presence_matrix'])
        percentages = matrix / matrix.sum(axis=1, keepdims=True) * 100
        ax.imshow(percentages, cmap='Blues', vmin=0, vmax=100)
        ax.set_xticks([0, 1], ['Có\nphát hiện', 'Không\nphát hiện'], fontsize=12)
        ax.set_yticks([0, 1], ['Có\nbóng', 'Không\ncó bóng'], fontsize=11)
        ax.set_xlabel('Dự đoán', fontsize=12)
        if ax is axes[0]:
            ax.set_ylabel('Nhãn thực tế', fontsize=11)
        ax.set_title(row['label'].replace(' giữ baseline', '\ngiữ baseline')
                     .replace(' được chọn', '\nđược chọn'), fontsize=12, weight='bold')
        for i in range(2):
            for j in range(2):
                count = f'{matrix[i, j]:,}'.replace(',', '.')
                percent = f'{percentages[i, j]:.2f}'.replace('.', ',')
                ax.text(j, i, f'{count}\n{percent}%', ha='center', va='center',
                        fontsize=14, color='white' if percentages[i, j] > 55 else '#111111')
        ax.set_xticks(np.arange(-.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 2, 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=2)
        ax.tick_params(which='minor', bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def generate():
    results = recount()
    tables, figures = OUT / 'tables', OUT / 'figures'
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    payload = dict(split='test', frames=4673, positive_frames=3999,
                   negative_frames=674, tolerance_px=5.0,
                   ground_truth_and_mask_source=TRUTH,
                   prediction_source='log/phase3/reports/test/<tag>/test_tracking_points.json',
                   matrix_rows=['ground_truth_present', 'ground_truth_absent'],
                   matrix_columns=['prediction_present', 'prediction_absent'],
                   percentage_normalization='row', configurations=results)
    (tables / 'test_confusion.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    fields = ['tag', 'label', 'method', 'frames', 'positive_frames', 'negative_frames',
              'correct_location', 'wrong_location', 'missed_positive', 'false_alarm',
              'true_negative']
    with (tables / 'test_error_breakdown.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    matrix_figure(results, ['cnn_finetuned', 'tracknet_prior', 'yolo_epoch02'],
                  figures / '13_test_confusion_selected.png')
    matrix_figure(results, ['cnn_prior', 'tracknet_prior', 'yolo_prior'],
                  figures / '14_test_confusion_baseline.png')
    print('Verified 5 configurations x 4,673 test frames against frozen point metrics.')
    return results


if __name__ == '__main__':
    generate()
