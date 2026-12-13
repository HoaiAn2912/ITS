"""Ingest local traffic videos (data/videos/{train,test,*.mp4}) and gt.csv into MySQL (videos & video_gt_segments)."""

import csv
import hashlib
from pathlib import Path

import cv2

from ..config import ROOT
from ..db import connect

VIDEO_EXTS = {'.mp4', '.avi', '.mkv', '.mov'}


def _sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _probe_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    dur = (frames / fps) if fps > 0 else 0.0
    return dict(width=w, height=h, fps=round(fps, 3), frame_count=frames, duration_sec=round(dur, 2))


def _infer_metadata(rel_path):
    name = rel_path.name.lower()
    parts = [p.lower() for p in rel_path.parts]
    if 'train' in parts:
        split = 'train'
    elif 'val' in parts:
        split = 'val'
    elif 'demo' in parts:
        split = 'demo'
    else:
        split = 'test'

    if name.startswith('normanniles'):
        return 'eydol_cctv', 'normanniles1', split, 'cctv'
    if name.startswith('50m_') or name.startswith('70m_') or name.startswith('dji_'):
        return 'uit_adrone', 'uit_drone_congkhuA', split, 'drone'
    if 'roboflow' in name:
        return 'roboflow_highway', 'roboflow_cam_01', split, 'cctv'
    if 'highway' in name:
        return 'github_highway', 'highway_cam_01', split, 'cctv'
    return 'local_video', rel_path.stem[:32], split, 'cctv'


def _get_or_create_camera(cur, source, code):
    cur.execute(
        'INSERT INTO cameras(camera_code, dataset_source, location_name) VALUES (%s, %s, %s) '
        'ON DUPLICATE KEY UPDATE camera_id=LAST_INSERT_ID(camera_id)',
        (code, source, f'{source}:{code}'),
    )
    return cur.lastrowid


def ingest_videos(videos_root=None, gt_csv=None):
    root_dir = Path(videos_root) if videos_root else (ROOT / 'data/videos')
    if not root_dir.exists():
        raise FileNotFoundError(f'videos directory not found: {root_dir}')

    video_files = sorted(p for p in root_dir.rglob('*') if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    ingested = 0
    path_to_id = {}

    with connect() as conn:
        with conn.cursor() as cur:
            for vf in video_files:
                rel = vf.relative_to(ROOT).as_posix()
                source, cam_code, split_name, preset = _infer_metadata(vf.relative_to(root_dir))
                meta = _probe_video(vf)
                if not meta:
                    continue
                cam_id = _get_or_create_camera(cur, source, cam_code)
                digest = _sha256_file(vf)
                cur.execute(
                    'INSERT INTO videos(file_path, file_name, file_hash_sha256, dataset_source, camera_id, '
                    'split_name, preset, width, height, fps, frame_count, duration_sec) '
                    'VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) '
                    'ON DUPLICATE KEY UPDATE '
                    'file_hash_sha256=VALUES(file_hash_sha256), split_name=VALUES(split_name), '
                    'preset=VALUES(preset), width=VALUES(width), height=VALUES(height), '
                    'fps=VALUES(fps), frame_count=VALUES(frame_count), duration_sec=VALUES(duration_sec), '
                    'video_id=LAST_INSERT_ID(video_id)',
                    (
                        rel,
                        vf.name,
                        digest,
                        source,
                        cam_id,
                        split_name,
                        preset,
                        meta['width'],
                        meta['height'],
                        meta['fps'],
                        meta['frame_count'],
                        meta['duration_sec'],
                    ),
                )
                path_to_id[rel] = cur.lastrowid
                ingested += 1

            gt_path = Path(gt_csv) if gt_csv else (root_dir / 'gt.csv')
            gt_count = 0
            if gt_path.is_file():
                with gt_path.open(encoding='utf-8-sig', newline='') as f:
                    for row in csv.DictReader(f):
                        rel = Path(row['video_path']).as_posix()
                        vid_id = path_to_id.get(rel)
                        if vid_id is None:
                            cur.execute('SELECT video_id FROM videos WHERE file_path=%s', (rel,))
                            found = cur.fetchone()
                            vid_id = found['video_id'] if found else None
                        if vid_id is None:
                            continue
                        cur.execute(
                            'INSERT INTO video_gt_segments(video_id, start_sec, end_sec, congestion_level, scenario) '
                            'VALUES (%s, %s, %s, %s, %s) '
                            'ON DUPLICATE KEY UPDATE congestion_level=VALUES(congestion_level), scenario=VALUES(scenario)',
                            (
                                vid_id,
                                float(row['start_sec']),
                                float(row['end_sec']),
                                int(row['congestion_level']),
                                row.get('scenario', 'general'),
                            ),
                        )
                        gt_count += 1
        conn.commit()
    return {'videos_ingested': ingested, 'gt_segments_ingested': gt_count}
