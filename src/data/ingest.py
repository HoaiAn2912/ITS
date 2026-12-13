import hashlib
import logging
import math
import re
from pathlib import Path

import cv2
import numpy as np

from ..config import ROOT, SETTINGS
from ..db import connect

LOG = logging.getLogger(__name__)
SOURCES = [('archive_daytime', ROOT / 'data/archive/daytime', 'daytime'),
           ('archive_nighttime', ROOT / 'data/archive/nighttime', 'nighttime'),
           ('image_ds', ROOT / 'data/image/ds', 'unknown')]


def parse_yolo(path, source):
    boxes, bad = [], 0
    if not path.exists():
        return boxes, 0
    for line in path.read_text(encoding='utf-8-sig', errors='replace').splitlines():
        try:
            parts = [float(v) for v in line.split()]
            if len(parts) != 5 or not all(map(math.isfinite, parts)):
                raise ValueError('five finite values required')
            raw, x, y, w, h = parts
            if not raw.is_integer() or int(raw) not in (range(4) if source == 'archive_daytime' else range(4, 8)):
                raise ValueError('invalid class')
            if not (0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1 and
                    0 <= x-w/2 and x+w/2 <= 1 and 0 <= y-h/2 and y+h/2 <= 1):
                raise ValueError('invalid box')
            boxes.append((int(raw) % 4, x, y, w, h))
        except ValueError:
            bad += 1
    return boxes, bad


def inspect_image(path):
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    try:
        gray = cv2.imdecode(np.frombuffer(content,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError('image decode failed')
        height,width = gray.shape
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        bright = float(gray.mean())
        q = SETTINGS['quality']
        status = ('corrupt' if min(width, height) < 64 else
                  'blurry' if blur < q['blur_min'] or not q['brightness_min'] <= bright <= q['brightness_max']
                  else 'valid')
        return digest, width, height, blur, bright, status
    except (OSError, ValueError, cv2.error):
        return digest, None, None, None, None, 'corrupt'


def ingest(limit_per_source=None):
    if limit_per_source is not None and limit_per_source <= 0:
        raise ValueError('limit-per-source must be positive')
    stats = {'images': 0, 'invalid_yolo_lines': 0}
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT file_path,file_hash_sha256 FROM images')
            existing_images = cur.fetchall()
            known_paths = {row['file_path'] for row in existing_images}
            known_hashes = {row['file_hash_sha256'] for row in existing_images}
            cur.execute('SELECT camera_id,dataset_source,camera_code FROM cameras')
            cameras = {(row['dataset_source'],row['camera_code']):row['camera_id'] for row in cur.fetchall()}
            for source, folder, lighting in SOURCES:
                if not folder.is_dir():
                    LOG.warning('Missing source folder: %s', folder)
                    continue
                paths = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png'})
                if limit_per_source is not None:
                    paths = paths[:limit_per_source]
                annotation_batch = []
                def flush_annotations():
                    if annotation_batch:
                        cur.executemany('INSERT INTO vehicle_annotations(image_id,class_id,x_center,y_center,width,height,source) '
                                        "VALUES (%s,%s,%s,%s,%s,%s,'yolo_archive')", annotation_batch)
                        annotation_batch.clear()
                for i, path in enumerate(paths, 1):
                    relative = path.relative_to(ROOT).as_posix()
                    if relative in known_paths:
                        stats['images'] += 1
                        continue
                    stem = path.stem
                    base = stem.split('_jpg.rf.')[0] if '_jpg.rf.' in stem else stem
                    match = re.match(r'^(cam_\d+)', base, re.I)
                    camera = match.group(1).lower() if match else ('ds_external' if source == 'image_ds' else 'unknown_night')
                    camera_id = cameras.get((source,camera))
                    if camera_id is None:
                        cur.execute('INSERT INTO cameras(camera_code,dataset_source) VALUES (%s,%s) '
                                    'ON DUPLICATE KEY UPDATE camera_id=LAST_INSERT_ID(camera_id)', (camera,source))
                        camera_id = cur.lastrowid
                        cameras[(source,camera)] = camera_id
                    digest, width, height, blur, bright, quality = inspect_image(path)
                    if digest in known_hashes and quality == 'valid':
                        quality = 'duplicate'
                    cur.execute('INSERT INTO images(file_path,file_name,file_hash_sha256,dataset_source,camera_id,base_frame_id,'
                                'is_augmented,lighting_condition,width,height,blur_score,brightness_mean,quality_status) '
                                'VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)',
                                (relative,path.name,digest,source,camera_id,base,int('.rf.' in stem),lighting,
                                 width,height,blur,bright,quality))
                    image_id = cur.lastrowid
                    known_paths.add(relative)
                    known_hashes.add(digest)
                    if source != 'image_ds':
                        boxes, bad = parse_yolo(path.with_suffix('.txt'), source)
                        stats['invalid_yolo_lines'] += bad
                        annotation_batch.extend((image_id,*box) for box in boxes)
                    stats['images'] += 1
                    if i % 500 == 0:
                        flush_annotations()
                        conn.commit()
                        LOG.info('%s: %d / %d', source, i, len(paths))
                flush_annotations()
                conn.commit()
            cur.execute("UPDATE images i JOIN (SELECT dataset_source,camera_id,base_frame_id,MIN(file_name) AS first_name "
                        "FROM images WHERE quality_status='valid' GROUP BY dataset_source,camera_id,base_frame_id) g "
                        "ON i.dataset_source=g.dataset_source AND i.camera_id=g.camera_id AND i.base_frame_id=g.base_frame_id "
                        "SET i.is_representative=(i.file_name=g.first_name) WHERE i.quality_status='valid'")
        conn.commit()
    return stats
