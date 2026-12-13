import json
import math
from pathlib import Path

import cv2
import numpy as np

from ..config import INFERENCE_SETTINGS


def validate_polygon(polygon):
    if not isinstance(polygon, (list, tuple)) or not 3 <= len(polygon) <= 64:
        raise ValueError('ROI polygon must contain 3-64 [x, y] points')
    pts = []
    for pt in polygon:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError('Each ROI point must be a [x, y] pair')
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)) or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError('ROI point coordinates must be normalized within [0, 1]')
        pts.append([x, y])
    if len({tuple(pt) for pt in pts}) != len(pts):
        raise ValueError('ROI polygon contains duplicate points')
    area2 = sum(
        pts[i][0] * pts[(i + 1) % len(pts)][1]
        - pts[(i + 1) % len(pts)][0] * pts[i][1]
        for i in range(len(pts))
    )
    if abs(area2) < 1e-6:
        raise ValueError('ROI polygon has zero area')

    def orientation(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a, b, c):
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    def intersects(a, b, c, d):
        o1, o2, o3, o4 = orientation(a, b, c), orientation(a, b, d), orientation(c, d, a), orientation(c, d, b)
        if o1 * o2 < 0 and o3 * o4 < 0:
            return True
        return ((abs(o1) < 1e-12 and on_segment(a, b, c))
                or (abs(o2) < 1e-12 and on_segment(a, b, d))
                or (abs(o3) < 1e-12 and on_segment(c, d, a))
                or (abs(o4) < 1e-12 and on_segment(c, d, b)))

    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if j == i + 1 or (i == 0 and j == len(pts) - 1):
                continue
            if intersects(pts[i], pts[(i + 1) % len(pts)], pts[j], pts[(j + 1) % len(pts)]):
                raise ValueError('ROI polygon must not intersect itself')
    return pts


def load_roi(roi_source=None):
    if roi_source is None:
        default_poly = INFERENCE_SETTINGS.get('roi', {}).get(
            'default_polygon',
            [[0.05, 0.98], [0.95, 0.98], [0.85, 0.25], [0.15, 0.25]],
        )
        return validate_polygon(default_poly)
    if isinstance(roi_source, (str, Path)):
        path = Path(roi_source)
        if path.exists():
            data = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(data, dict) and 'polygon' in data:
                data = data['polygon']
            return validate_polygon(data)
        data = json.loads(str(roi_source))
        if isinstance(data, dict) and 'polygon' in data:
            data = data['polygon']
        return validate_polygon(data)
    return validate_polygon(roi_source)


def point_in_polygon(x, y, polygon):
    contour = np.asarray(polygon, dtype=np.float32).reshape((-1, 1, 2))
    return cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0


def filter_detections_in_roi(detections, polygon):
    if not polygon:
        return list(detections)
    kept = []
    for det in detections:
        cx = det['x_center']
        cy_bottom = min(1.0, det['y_center'] + det['height'] / 2.0)
        if point_in_polygon(cx, cy_bottom, polygon) or point_in_polygon(cx, det['y_center'], polygon):
            kept.append(det)
    return kept


def roi_occupancy_ratio(detections, polygon=None, grid_size=100):
    grid = int(grid_size)
    if grid <= 0:
        raise ValueError('grid_size must be positive')
    if polygon:
        roi_mask = np.zeros((grid, grid), dtype=np.uint8)
        pts = np.round(np.asarray(polygon, dtype=np.float64) * (grid - 1)).astype(np.int32)
        cv2.fillPoly(roi_mask, [pts], 1)
        roi_bool = roi_mask.astype(bool)
    else:
        roi_bool = np.ones((grid, grid), dtype=bool)
    roi_pixels = int(roi_bool.sum())
    if roi_pixels == 0:
        return 0.0
    veh_mask = np.zeros((grid, grid), dtype=bool)
    for det in detections:
        x, y, w, h = det['x_center'], det['y_center'], det['width'], det['height']
        x0 = max(0, math.floor((x - w / 2.0) * grid))
        x1 = min(grid, math.ceil((x + w / 2.0) * grid))
        y0 = max(0, math.floor((y - h / 2.0) * grid))
        y1 = min(grid, math.ceil((y + h / 2.0) * grid))
        if x1 > x0 and y1 > y0:
            veh_mask[y0:y1, x0:x1] = True
    overlap = int((veh_mask & roi_bool).sum())
    return float(overlap / roi_pixels)


def save_camera_roi(camera_id, polygon, roi_name='default_road', calibration=None):
    """Persist or update a validated normalized ROI polygon for a camera in MySQL."""
    if not isinstance(camera_id, int) or camera_id <= 0:
        raise ValueError('camera_id must be a positive integer')
    name = str(roi_name or '').strip()
    if not name or len(name) > 64:
        raise ValueError('roi_name must be 1-64 characters')
    pts = validate_polygon(polygon)
    cal_json = json.dumps(calibration, ensure_ascii=False) if calibration is not None else None
    from ..db import connect

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT camera_id FROM cameras WHERE camera_id=%s FOR UPDATE', (camera_id,))
            if not cur.fetchone():
                raise ValueError(f'camera not found: {camera_id}')
            cur.execute('UPDATE camera_rois SET is_active=0 WHERE camera_id=%s', (camera_id,))
            cur.execute(
                'INSERT INTO camera_rois(camera_id, roi_name, polygon_json, calibration_json, is_active) '
                'VALUES (%s, %s, %s, %s, 1) '
                'ON DUPLICATE KEY UPDATE polygon_json=VALUES(polygon_json), '
                'calibration_json=VALUES(calibration_json), is_active=1',
                (camera_id, name, json.dumps(pts), cal_json),
            )
            cur.execute(
                'SELECT roi_id FROM camera_rois WHERE camera_id=%s AND roi_name=%s',
                (camera_id, name),
            )
            roi_id = cur.fetchone()['roi_id']
        conn.commit()
    return {'roi_id': roi_id, 'camera_id': camera_id, 'roi_name': name, 'polygon': pts}


def get_active_roi(camera_id):
    """Fetch the active normalized ROI polygon for a camera from MySQL, or None if unset."""
    if not isinstance(camera_id, int) or camera_id <= 0:
        raise ValueError('camera_id must be a positive integer')
    from ..db import connect

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                'SELECT roi_id, roi_name, polygon_json, calibration_json '
                'FROM camera_rois WHERE camera_id=%s AND is_active=1 '
                'ORDER BY roi_id DESC LIMIT 1',
                (camera_id,),
            )
            row = cur.fetchone()
    if not row:
        return None
    poly = row['polygon_json']
    if isinstance(poly, str):
        poly = json.loads(poly)
    cal = row['calibration_json']
    if isinstance(cal, str):
        cal = json.loads(cal)
    return {
        'roi_id': row['roi_id'],
        'camera_id': camera_id,
        'roi_name': row['roi_name'],
        'polygon': validate_polygon(poly),
        'calibration': cal,
    }
