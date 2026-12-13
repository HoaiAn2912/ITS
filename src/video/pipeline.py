import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from ..config import INFERENCE_SETTINGS
from ..vision.detector import PCU_WEIGHTS, VehicleDetector
from ..vision.roi import filter_detections_in_roi, load_roi, roi_occupancy_ratio
from ..vision.visualizer import LEVEL_META, draw_frame_overlay
from .line_counter import VirtualLineCounter
from .metrics import MotionMetricsTracker
from .temporal import TemporalCongestionAnalyzer


def _save_video_job(
    source_path, model_version, summary, output_media_path, events, timeline=None,
    camera_id=None, preset='cctv', avg_flow_per_min=0.0,
):
    from ..db import connect

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO inference_jobs(input_type, source_path, camera_id, model_version, preset, status, "
                "summary_json, output_media_path, completed_at) "
                "VALUES ('video', %s, %s, %s, %s, 'completed', %s, %s, NOW())",
                (
                    str(source_path),
                    camera_id,
                    model_version,
                    preset or 'cctv',
                    json.dumps(summary, ensure_ascii=False),
                    str(output_media_path) if output_media_path else None,
                ),
            )
            job_id = cur.lastrowid
            if events:
                cur.executemany(
                    "INSERT INTO video_congestion_events(job_id, start_sec, end_sec, congestion_level, "
                    "avg_pcu, avg_occupancy, avg_speed_norm, stopped_ratio, avg_flow_per_min) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    [
                        (
                            job_id,
                            e['start_sec'],
                            e['end_sec'],
                            e['congestion_level'],
                            e['avg_pcu'],
                            e['avg_occupancy'],
                            e['avg_speed_norm'],
                            e['stopped_ratio'],
                            float(avg_flow_per_min or 0.0),
                        )
                        for e in events
                    ],
                )
            if timeline:
                cur.executemany(
                    "INSERT INTO video_timeline_metrics(job_id, timestamp_sec, raw_level, congestion_level, "
                    "avg_pcu, avg_occupancy, avg_speed_norm, stopped_ratio, flow_rate_per_min) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    [
                        (
                            job_id,
                            pt['timestamp_sec'],
                            pt.get('raw_level', pt['congestion_level']),
                            pt['congestion_level'],
                            pt['avg_pcu'],
                            pt['avg_occupancy'],
                            pt['avg_speed_norm'],
                            pt['stopped_ratio'],
                            float(pt.get('flow_rate_per_min', avg_flow_per_min or 0.0)),
                        )
                        for pt in timeline
                    ],
                )
        conn.commit()
    return job_id


def _transcode_h264_for_browser(video_path):
    """Convert OpenCV mp4v output to browser-compatible H.264 (yuv420p + faststart) when ffmpeg is available."""
    path = Path(video_path)
    if not path.is_file():
        return
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return
    tmp_out = path.with_name(f'{path.stem}_h264{path.suffix}')
    cmd = [
        ffmpeg_exe, '-y', '-loglevel', 'error',
        '-i', str(path),
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-preset', 'ultrafast',
        '-movflags', '+faststart',
        str(tmp_out),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=120)
        if res.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
            tmp_out.replace(path)
        else:
            tmp_out.unlink(missing_ok=True)
    except Exception:
        tmp_out.unlink(missing_ok=True)


def resolve_preset(preset_name=None):
    presets = INFERENCE_SETTINGS.get('presets', {})
    if not preset_name:
        return {}
    if preset_name not in presets:
        raise ValueError(f'unknown preset: {preset_name}; expected one of {sorted(presets)}')
    return dict(presets[preset_name])


def analyze_video(
    video_path,
    weights=None,
    roi=None,
    target_fps=None,
    save_vis=None,
    tracker=None,
    confirm_sec=None,
    max_seconds=None,
    preset=None,
    imgsz=None,
    save_db=False,
    camera_id=None,
    progress_cb=None,
    full_timeline=False,
):
    src_str = str(video_path)
    is_stream = src_str.lower().startswith(('rtsp://', 'http://', 'https://')) or src_str.isdigit()
    if is_stream:
        if max_seconds is None or float(max_seconds) <= 0:
            raise ValueError('--max-seconds must be positive for live RTSP/HTTP/webcam streams')
        cap_target = int(src_str) if src_str.isdigit() else src_str
    else:
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f'video not found: {path}')
        cap_target = str(path)

    preset_cfg = resolve_preset(preset)
    vid_cfg = dict(INFERENCE_SETTINGS.get('video', {}))
    if 'stop_speed_threshold' in preset_cfg:
        vid_cfg['stop_speed_threshold'] = preset_cfg['stop_speed_threshold']
    if confirm_sec is not None:
        vid_cfg['confirm_congested_sec'] = float(confirm_sec)

    fps_target = float(target_fps if target_fps is not None else vid_cfg.get('target_fps', 5.0))
    if fps_target <= 0:
        raise ValueError('target_fps must be positive')
    tracker_name = tracker or preset_cfg.get('tracker') or vid_cfg.get('tracker', 'bytetrack.yaml')
    eff_imgsz = imgsz if imgsz is not None else preset_cfg.get('imgsz')
    eff_conf = preset_cfg.get('conf')
    roi_polygon = load_roi(roi if roi is not None else preset_cfg.get('roi_polygon'))
    grid_size = int(INFERENCE_SETTINGS.get('roi', {}).get('grid_size', 100))
    if roi is not None and roi_polygon:
        ys = [pt[1] for pt in roi_polygon]
        line_y = float(0.5 * (min(ys) + max(ys)))
    else:
        line_y = float(vid_cfg.get('line_y', 0.65))

    cap = cv2.VideoCapture(cap_target)
    if not cap.isOpened():
        raise RuntimeError(f'failed to open video: {video_path}')

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_stride = max(1, int(round(src_fps / fps_target)))
    eff_fps = src_fps / frame_stride

    writer = None
    out_vis_path = None
    if save_vis:
        out_vis_path = Path(save_vis)
        out_vis_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(out_vis_path), fourcc, eff_fps, (width, height))

    detector = VehicleDetector(weights=weights, conf=eff_conf, imgsz=eff_imgsz)
    motion = MotionMetricsTracker(stop_speed_threshold=vid_cfg.get('stop_speed_threshold', 0.08))
    line_counter = VirtualLineCounter(line_y=line_y)
    temporal = TemporalCongestionAnalyzer(vid_cfg)

    frame_idx = 0
    processed = 0
    duration_sec = 0.0
    unique_tracks_in_roi = {}
    flow_stats = {'crossed_vehicles': 0, 'flow_rate_per_min': 0.0, 'pcu_flow_per_min': 0.0}
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = frame_idx / src_fps
            if max_seconds is not None and timestamp > float(max_seconds):
                break
            if frame_idx % frame_stride == 0:
                duration_sec = timestamp
                raw_dets = detector.track(frame, tracker=tracker_name, persist=True)
                roi_dets = filter_detections_in_roi(raw_dets, roi_polygon)
                for d in roi_dets:
                    tid = d.get('track_id')
                    if tid is not None and tid not in unique_tracks_in_roi:
                        unique_tracks_in_roi[tid] = d['class_id']
                counts = [sum(d['class_id'] == k for d in roi_dets) for k in range(4)]
                pcu = sum(counts[k] * PCU_WEIGHTS[k] for k in range(4))
                occ = roi_occupancy_ratio(roi_dets, roi_polygon, grid_size=grid_size)
                m_stats = motion.update(timestamp, roi_dets)
                flow_stats = line_counter.update(timestamp, roi_dets)
                t_point = temporal.update(
                    timestamp,
                    pcu,
                    occ,
                    m_stats['avg_speed_norm'],
                    m_stats['stopped_ratio'],
                    m_stats['speed_samples'],
                )
                processed += 1

                if writer is not None:
                    hud_stats = {
                        'congestion_level': t_point['congestion_level'],
                        'motorbike_count': counts[0],
                        'car_count': counts[1],
                        'bus_count': counts[2],
                        'truck_count': counts[3],
                        'total_vehicles': sum(counts),
                        'counted_unique': len(unique_tracks_in_roi),
                        'pcu_score': pcu,
                        'roi_occupancy': occ,
                        'avg_speed_norm': t_point['avg_speed_norm'],
                        'stopped_ratio': t_point['stopped_ratio'],
                        'flow_rate_per_min': flow_stats['flow_rate_per_min'],
                    }
                    annotated = draw_frame_overlay(
                        frame, roi_dets, roi_polygon, hud_stats, trails=m_stats['trails'], line_y=line_y
                    )
                    writer.write(annotated)

                if progress_cb and total_frames > 0:
                    denom = min(total_frames, int(max_seconds * src_fps)) if max_seconds else total_frames
                    progress_cb(min(1.0, frame_idx / max(1, denom)))
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if out_vis_path is not None and out_vis_path.is_file():
        _transcode_h264_for_browser(out_vis_path)

    timeline = temporal.timeline
    events = temporal.extract_events(min_level=1)
    congested_events = [e for e in events if e['congestion_level'] == 2]
    levels = [p['congestion_level'] for p in timeline]
    if congested_events:
        overall_level = 2
    elif levels and (sum(1 for lv in levels if lv >= 1) / len(levels)) >= 0.25:
        overall_level = 1
    else:
        overall_level = 0
    unique_by_cls = [sum(1 for c in unique_tracks_in_roi.values() if c == k) for k in range(4)]
    unique_total = len(unique_tracks_in_roi)
    eff_flow_per_min = (
        round(unique_total / max(duration_sec / 60.0, 1e-3), 1)
        if duration_sec > 0
        else flow_stats['flow_rate_per_min']
    )
    if full_timeline:
        compact_timeline = timeline
    else:
        compact_timeline = []
        last_sec = -1
        for pt in timeline:
            sec_bucket = int(pt['timestamp_sec'])
            if sec_bucket != last_sec:
                compact_timeline.append(pt)
                last_sec = sec_bucket

    result = {
        'video': src_str,
        'preset': preset or 'default',
        'imgsz': detector.imgsz,
        'duration_sec': round(duration_sec, 2),
        'source_fps': round(src_fps, 2),
        'effective_fps': round(eff_fps, 2),
        'processed_frames': processed,
        'detector_weights': detector.weights,
        'tracker': tracker_name,
        'overall_level': overall_level,
        'overall_label': LEVEL_META[overall_level][0],
        'has_congestion': overall_level == 2,
        'max_pcu': round(max((p['avg_pcu'] for p in timeline), default=0.0), 2),
        'avg_pcu': round(float(np.mean([p['avg_pcu'] for p in timeline])) if timeline else 0.0, 2),
        'avg_occupancy': round(float(np.mean([p['avg_occupancy'] for p in timeline])) if timeline else 0.0, 4),
        'avg_speed_norm': round(float(np.mean([p['avg_speed_norm'] for p in timeline])) if timeline else 0.0, 3),
        'avg_stopped_ratio': round(float(np.mean([p['stopped_ratio'] for p in timeline])) if timeline else 0.0, 3),
        'unique_vehicles_in_roi': unique_total,
        'unique_by_class': {
            'motorbike': unique_by_cls[0],
            'car': unique_by_cls[1],
            'bus': unique_by_cls[2],
            'truck': unique_by_cls[3],
        },
        'crossed_vehicles': flow_stats['crossed_vehicles'],
        'avg_flow_per_min': max(flow_stats['flow_rate_per_min'], eff_flow_per_min),
        'pcu_flow_per_min': flow_stats['pcu_flow_per_min'],
        'congestion_events': congested_events,
        'all_events': events,
        'timeline': compact_timeline,
        'output_video': str(out_vis_path) if out_vis_path else None,
    }

    if save_db:
        job_summary = {k: v for k, v in result.items() if k != 'timeline'}
        result['job_id'] = _save_video_job(
            src_str,
            f"{Path(detector.weights).name}+{tracker_name}",
            job_summary,
            out_vis_path,
            events,
            timeline=compact_timeline,
            camera_id=camera_id,
            preset=preset or 'cctv',
            avg_flow_per_min=flow_stats['flow_rate_per_min'],
        )
    return result
