from ..vision.detector import PCU_WEIGHTS


class VirtualLineCounter:
    """Counts unique tracked vehicles crossing a normalized horizontal virtual line."""

    def __init__(self, line_y=0.65):
        self.line_y = float(line_y)
        self.prev_y = {}
        self.counted_ids = set()
        self.total_vehicles = 0
        self.total_pcu = 0.0

    def update(self, timestamp, detections):
        for det in detections:
            tid = det.get('track_id')
            if tid is None:
                continue
            cy = float(det['y_center']) + float(det.get('height', 0.0)) / 2.0
            prev = self.prev_y.get(tid)
            self.prev_y[tid] = cy
            if prev is None or tid in self.counted_ids:
                continue
            if (prev < self.line_y <= cy) or (prev > self.line_y >= cy):
                self.counted_ids.add(tid)
                self.total_vehicles += 1
                self.total_pcu += float(PCU_WEIGHTS.get(det['class_id'], 1.0))

        minutes = max(float(timestamp) / 60.0, 1e-3)
        return {
            'crossing_count': self.total_vehicles,
            'crossing_pcu': round(self.total_pcu, 4),
            'crossed_vehicles': self.total_vehicles,
            'flow_rate_per_min': round(self.total_vehicles / minutes, 1) if timestamp > 0 else 0.0,
            'pcu_flow_per_min': round(self.total_pcu / minutes, 1) if timestamp > 0 else 0.0,
        }
