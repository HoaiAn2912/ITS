import cv2
import numpy as np

LEVEL_META = {
    0: ('FREE FLOW', (70, 195, 65)),      # Green (BGR)
    1: ('MODERATE', (0, 185, 255)),       # Amber (BGR)
    2: ('CONGESTED', (55, 65, 235)),      # Red (BGR)
}

CLASS_COLORS = {
    0: (255, 190, 40),   # motorbike - cyan-blue
    1: (90, 220, 110),   # car - green
    2: (0, 150, 255),    # bus - orange
    3: (210, 90, 255),   # truck - purple
}


def draw_frame_overlay(frame, detections, roi_polygon=None, stats=None, trails=None, line_y=None):
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # 1. Draw translucent ROI polygon
    if roi_polygon:
        pts = np.round(np.asarray(roi_polygon, dtype=np.float64) * np.array([w, h])).astype(np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [pts], (255, 220, 120))
        cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0, canvas)
        cv2.polylines(canvas, [pts], isClosed=True, color=(255, 220, 90), thickness=2)

    # 1b. Draw virtual counting line (video mode)
    if line_y is not None:
        ly = int(max(0, min(h - 1, round(float(line_y) * h))))
        cv2.line(canvas, (0, ly), (w - 1, ly), (0, 230, 230), 2)

    # 2. Draw motion trails (video mode)
    if trails:
        for tid, pts_norm in trails.items():
            if len(pts_norm) < 2:
                continue
            pts_px = [(int(px * w), int(py * h)) for px, py in pts_norm]
            for i in range(1, len(pts_px)):
                cv2.line(canvas, pts_px[i - 1], pts_px[i], (0, 255, 255), 2)

    if line_y is not None:
        y_px = int(float(line_y) * h)
        cv2.line(canvas, (0, y_px), (w - 1, y_px), (255, 255, 80), 2)

    # 3. Draw vehicle bounding boxes
    for det in detections:
        x1 = max(0, int(det['x1']))
        y1 = max(0, int(det['y1']))
        x2 = min(w - 1, int(det['x2']))
        y2 = min(h - 1, int(det['y2']))
        color = CLASS_COLORS.get(det['class_id'], (200, 200, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = det['class_name'][:4]
        if det.get('track_id') is not None:
            tag = f"#{det['track_id']} {tag}"
        else:
            tag = f"{tag} {det['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(canvas, tag, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA)

    # 4. Draw HUD status panel
    if stats:
        level = int(stats.get('congestion_level', 0))
        label_text, badge_color = LEVEL_META.get(level, ('UNKNOWN', (180, 180, 180)))
        lines = [
            f"STATUS: {label_text}",
            f"Vehicles: {stats.get('total_vehicles', 0)} (M:{stats.get('motorbike_count', 0)} C:{stats.get('car_count', 0)} B:{stats.get('bus_count', 0)} T:{stats.get('truck_count', 0)})",
            f"PCU: {stats.get('pcu_score', 0.0):.1f} | ROI Occ: {stats.get('roi_occupancy', 0.0) * 100:.1f}%",
        ]
        if 'avg_speed_norm' in stats:
            flow_txt = f" | Flow: {stats['flow_rate_per_min']:.0f}/m" if 'flow_rate_per_min' in stats else ''
            lines.append(
                f"Speed: {stats['avg_speed_norm']:.2f} h/s | Stop: {stats.get('stopped_ratio', 0.0) * 100:.0f}%{flow_txt}"
            )
        if 'counted_unique' in stats:
            lines.append(f"Counted in ROI: {stats['counted_unique']} vehicles")
        if 'flow_rate_per_min' in stats:
            lines.append(
                f"Flow: {stats['flow_rate_per_min']:.1f} veh/min | {stats.get('pcu_flow_per_min', 0):.1f} PCU/min"
            )
        if 'score_level_2' in stats and stats['score_level_2'] is not None:
            lines.append(f"Level 2 score: {stats['score_level_2'] * 100:.1f}%")

        box_w = min(w - 20, 390)
        box_h = 24 + 22 * len(lines)
        hud = canvas.copy()
        cv2.rectangle(hud, (12, 12), (12 + box_w, 12 + box_h), (20, 24, 32), -1)
        cv2.addWeighted(hud, 0.78, canvas, 0.22, 0, canvas)
        cv2.rectangle(canvas, (12, 12), (12 + box_w, 12 + box_h), badge_color, 2)
        for idx, line in enumerate(lines):
            color = badge_color if idx == 0 else (240, 244, 248)
            scale = 0.62 if idx == 0 else 0.50
            thick = 2 if idx == 0 else 1
            cv2.putText(
                canvas,
                line,
                (22, 36 + idx * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thick,
                cv2.LINE_AA,
            )
    return canvas
