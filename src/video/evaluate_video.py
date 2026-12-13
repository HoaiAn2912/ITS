from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from ..config import ROOT
from .pipeline import analyze_video


def _macro_f1(y_true, y_pred, num_classes=3):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    scores = []
    for c in range(num_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        if denom > 0:
            scores.append(2 * tp / denom)
    return float(np.mean(scores)) if scores else 0.0


def event_counts(gt_events, pred_events):
    """One-to-one overlap matching between ground-truth and predicted time intervals."""
    matched_gt = set()
    tp = 0
    for pred in pred_events:
        p0, p1 = float(pred['start_sec']), float(pred['end_sec'])
        hit = None
        for idx, gt in enumerate(gt_events):
            if idx in matched_gt:
                continue
            g0, g1 = float(gt['start_sec']), float(gt['end_sec'])
            if min(p1, g1) >= max(p0, g0):
                hit = idx
                break
        if hit is not None:
            matched_gt.add(hit)
            tp += 1
    fp = len(pred_events) - tp
    fn = len(gt_events) - tp
    return {'tp': tp, 'fp': fp, 'fn': fn}


def evaluate_video(manifest_path, weights=None, roi=None, fps=5.0, confirm_sec=None):
    return evaluate_video_manifest(manifest_path, weights=weights, roi=roi, fps=fps or 5.0, confirm_sec=confirm_sec)


def evaluate_video_manifest(manifest_path, weights=None, roi=None, fps=5.0, confirm_sec=None):
    """Evaluate video congestion pipeline against a CSV ground-truth manifest."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f'video ground-truth manifest not found: {path}')

    by_video = defaultdict(list)
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            by_video[row['video_path']].append({
                'start_sec': float(row['start_sec']),
                'end_sec': float(row['end_sec']),
                'level': int(row['congestion_level']),
                'scenario': row.get('scenario', 'general'),
                'preset': row.get('preset') or None,
            })

    y_true, y_pred = [], []
    ev_tp = ev_fp = ev_fn = 0
    red_light_total = 0
    red_light_false_alarms = 0
    per_video = []

    for rel_video, segments in by_video.items():
        v_path = Path(rel_video)
        if not v_path.is_absolute():
            v_path = ROOT / v_path
        max_end = max(s['end_sec'] for s in segments)
        preset = segments[0]['preset']
        res = analyze_video(
            v_path,
            weights=weights,
            roi=roi,
            target_fps=fps,
            confirm_sec=confirm_sec,
            max_seconds=max_end,
            preset=preset,
            full_timeline=True,
        )
        timeline = res.get('timeline', [])
        for pt in timeline:
            t = float(pt['timestamp_sec'])
            matched_seg = None
            for seg in segments:
                if seg['start_sec'] <= t < seg['end_sec']:
                    matched_seg = seg
                    break
            if matched_seg is None:
                for seg in segments:
                    if seg['start_sec'] <= t <= seg['end_sec']:
                        matched_seg = seg
                        break
            if matched_seg is not None:
                y_true.append(matched_seg['level'])
                y_pred.append(int(pt['congestion_level']))

        gt_cong = [s for s in segments if s['level'] == 2]
        pred_cong = res.get('congestion_events', [])
        ec = event_counts(gt_cong, pred_cong)
        ev_tp += ec['tp']
        ev_fp += ec['fp']
        ev_fn += ec['fn']

        for seg in segments:
            if seg['scenario'] == 'red_light':
                red_light_total += 1
                seg_pts = [p for p in timeline if seg['start_sec'] <= p['timestamp_sec'] <= seg['end_sec']]
                if any(p['congestion_level'] == 2 for p in seg_pts):
                    red_light_false_alarms += 1

        per_video.append({
            'video': rel_video,
            'preset': res.get('preset', preset or 'default'),
            'overall_level': res.get('overall_level'),
            'avg_pcu': res.get('avg_pcu'),
            'avg_occupancy': res.get('avg_occupancy'),
            'avg_speed_norm': res.get('avg_speed_norm'),
            'avg_stopped_ratio': res.get('avg_stopped_ratio'),
            'avg_flow_per_min': res.get('avg_flow_per_min'),
        })

    acc = float((np.asarray(y_true) == np.asarray(y_pred)).mean()) if y_true else 0.0
    macro_f1 = _macro_f1(y_true, y_pred, 3) if y_true else 0.0
    ev_denom = 2 * ev_tp + ev_fp + ev_fn
    event_f1 = round(2 * ev_tp / ev_denom, 4) if ev_denom > 0 else None
    red_light_far = round(red_light_false_alarms / red_light_total, 4) if red_light_total > 0 else None

    reports_dir = ROOT / 'outputs/reports'
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_json = reports_dir / 'video_eval.json'
    report_md = reports_dir / 'video_eval.md'

    summary = {
        'manifest': str(path),
        'videos_evaluated': len(by_video),
        'frames_evaluated': len(y_true),
        'frame_accuracy': round(acc, 4),
        'frame_macro_f1': round(macro_f1, 4),
        'event_f1': event_f1,
        'event_counts': {'tp': ev_tp, 'fp': ev_fp, 'fn': ev_fn},
        'red_light_segments': red_light_total,
        'red_light_false_alarm_rate': red_light_far,
        'per_video': per_video,
        'report_json': str(report_json),
        'report_markdown': str(report_md),
    }

    report_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    md = [
        '# Video Congestion Evaluation',
        '',
        f'- videos_evaluated: {summary["videos_evaluated"]}',
        f'- frames_evaluated: {summary["frames_evaluated"]}',
        f'- frame_accuracy: {summary["frame_accuracy"]}',
        f'- frame_macro_f1: {summary["frame_macro_f1"]}',
        f'- event_f1: {summary["event_f1"]}',
        f'- red_light_false_alarm_rate: {summary["red_light_false_alarm_rate"]} ({red_light_false_alarms}/{red_light_total})',
    ]
    report_md.write_text('\n'.join(md) + '\n', encoding='utf-8')
    return summary
