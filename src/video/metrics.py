from collections import deque
import math

import numpy as np


class MotionMetricsTracker:
    """Computes scale-invariant normalized speed, stopped ratio, and dwell time from tracked boxes."""

    def __init__(self, stop_speed_threshold=0.08, max_history_sec=4.0, trail_len=15):
        self.stop_speed_threshold = float(stop_speed_threshold)
        self.max_history_sec = float(max_history_sec)
        self.trail_len = int(trail_len)
        self.tracks = {}

    def update(self, timestamp, detections):
        active_ids = set()
        speeds = []
        dwells = []

        for det in detections:
            tid = det.get('track_id')
            if tid is None:
                continue
            active_ids.add(tid)
            entry = self.tracks.get(tid)
            if entry is None:
                entry = {
                    'first_seen': timestamp,
                    'last_seen': timestamp,
                    'history': deque(maxlen=self.trail_len),
                }
                self.tracks[tid] = entry
            entry['last_seen'] = timestamp
            entry['history'].append((timestamp, det['x_center'], det['y_center'], det['height']))
            dwells.append(max(0.0, timestamp - entry['first_seen']))

            hist = entry['history']
            if len(hist) >= 2:
                # Compare against a point ~0.5-1.5s earlier if available for smoother velocity
                ref = hist[0]
                for pt in hist:
                    if timestamp - pt[0] <= 1.5:
                        ref = pt
                        break
                dt = timestamp - ref[0]
                if dt > 1e-3:
                    dist = math.hypot(det['x_center'] - ref[1], det['y_center'] - ref[2])
                    scale = max(0.02, 0.5 * (det['height'] + ref[3]))
                    speeds.append(dist / (dt * scale))

        # Prune stale tracks
        stale = [tid for tid, info in self.tracks.items() if timestamp - info['last_seen'] > self.max_history_sec]
        for tid in stale:
            del self.tracks[tid]

        if speeds:
            arr = np.asarray(speeds, dtype=float)
            avg_speed = float(arr.mean())
            p25_speed = float(np.percentile(arr, 25))
            stopped_ratio = float((arr < self.stop_speed_threshold).mean())
        else:
            avg_speed = 0.0
            p25_speed = 0.0
            stopped_ratio = 0.0

        avg_dwell = float(np.mean(dwells)) if dwells else 0.0
        trails = {
            tid: [(pt[1], pt[2]) for pt in self.tracks[tid]['history']]
            for tid in active_ids
            if tid in self.tracks
        }
        return {
            'tracked_vehicles': len(active_ids),
            'speed_samples': len(speeds),
            'avg_speed_norm': avg_speed,
            'p25_speed_norm': p25_speed,
            'stopped_ratio': stopped_ratio,
            'avg_dwell_time': avg_dwell,
            'trails': trails,
        }
