from collections import deque

import numpy as np

from ..config import INFERENCE_SETTINGS


class TemporalCongestionAnalyzer:
    """Sliding-window smoothing and hysteresis state machine to separate traffic jams from red lights."""

    def __init__(self, config=None):
        defaults = INFERENCE_SETTINGS.get('video', {})
        cfg = {**defaults, **(config or {})}
        self.window_sec = float(cfg.get('window_sec', 15.0))
        self.slow_speed_threshold = float(cfg.get('slow_speed_threshold', 0.25))
        self.confirm_congested_sec = float(cfg.get('confirm_congested_sec', 25.0))
        self.clear_congested_sec = float(cfg.get('clear_congested_sec', 10.0))
        self.min_stopped_ratio_congested = float(cfg.get('min_stopped_ratio_congested', 0.45))
        self.min_occupancy_congested = float(cfg.get('min_occupancy_congested', 0.22))
        self.min_pcu_congested = float(cfg.get('min_pcu_congested', 6.0))
        self.min_occupancy_moderate = float(cfg.get('min_occupancy_moderate', 0.12))
        self.min_pcu_moderate = float(cfg.get('min_pcu_moderate', 3.5))

        self.window = deque()
        self.timeline = []
        self.current_level = 0
        self._congested_since = None
        self._clear_since = None

    def _raw_level(self, avg_pcu, avg_occ, avg_speed, avg_stopped, has_motion):
        high_density = avg_occ >= self.min_occupancy_congested or avg_pcu >= self.min_pcu_congested
        # Prevent 1-2 fast-moving vehicles inside a small user-drawn ROI from triggering MODERATE
        med_density = (
            avg_pcu >= self.min_pcu_moderate
            or (avg_occ >= self.min_occupancy_moderate and avg_pcu >= 2.0)
        )
        slow_or_stopped = (
            (avg_stopped >= self.min_stopped_ratio_congested or avg_speed <= self.slow_speed_threshold)
            if has_motion
            else True
        )
        if high_density and slow_or_stopped and avg_pcu >= 2.5:
            return 2
        if med_density or (high_density and avg_pcu >= 2.5 and not slow_or_stopped):
            return 1
        return 0

    def update(self, timestamp, pcu_score, roi_occupancy, avg_speed_norm, stopped_ratio, speed_samples=1):
        self.window.append({
            't': float(timestamp),
            'pcu': float(pcu_score),
            'occ': float(roi_occupancy),
            'speed': float(avg_speed_norm),
            'stopped': float(stopped_ratio),
            'has_motion': speed_samples > 0,
        })
        while len(self.window) > 1 and (timestamp - self.window[0]['t']) > self.window_sec:
            self.window.popleft()

        avg_pcu = float(np.mean([x['pcu'] for x in self.window]))
        avg_occ = float(np.mean([x['occ'] for x in self.window]))
        motion_pts = [x for x in self.window if x['has_motion']]
        has_motion = len(motion_pts) > 0
        avg_speed = float(np.mean([x['speed'] for x in motion_pts])) if has_motion else 0.0
        avg_stopped = float(np.mean([x['stopped'] for x in motion_pts])) if has_motion else 0.0

        raw = self._raw_level(avg_pcu, avg_occ, avg_speed, avg_stopped, has_motion)

        if raw == 2:
            self._clear_since = None
            if self.current_level < 2:
                if self._congested_since is None:
                    self._congested_since = timestamp
                if (timestamp - self._congested_since) >= self.confirm_congested_sec:
                    self.current_level = 2
                else:
                    self.current_level = 1
        else:
            self._congested_since = None
            if self.current_level == 2:
                if self._clear_since is None:
                    self._clear_since = timestamp
                if (timestamp - self._clear_since) >= self.clear_congested_sec:
                    self.current_level = raw
                    self._clear_since = None
            else:
                self.current_level = raw

        point = {
            'timestamp_sec': round(float(timestamp), 2),
            'raw_level': raw,
            'congestion_level': self.current_level,
            'avg_pcu': round(avg_pcu, 2),
            'avg_occupancy': round(avg_occ, 4),
            'avg_speed_norm': round(avg_speed, 3),
            'stopped_ratio': round(avg_stopped, 3),
        }
        self.timeline.append(point)
        return point

    def extract_events(self, min_level=1, min_duration_sec=2.0):
        events = []
        active = None
        for pt in self.timeline:
            lvl = pt['congestion_level']
            if lvl >= min_level:
                if active is None or active['congestion_level'] != lvl:
                    if active is not None:
                        ev = self._finalize_event(active)
                        if ev['congestion_level'] == 2 or ev['duration_sec'] >= float(min_duration_sec):
                            events.append(ev)
                    active = {
                        'start_sec': pt['timestamp_sec'],
                        'end_sec': pt['timestamp_sec'],
                        'congestion_level': lvl,
                        'points': [pt],
                    }
                else:
                    active['end_sec'] = pt['timestamp_sec']
                    active['points'].append(pt)
            else:
                if active is not None:
                    ev = self._finalize_event(active)
                    if ev['congestion_level'] == 2 or ev['duration_sec'] >= float(min_duration_sec):
                        events.append(ev)
                    active = None
        if active is not None:
            ev = self._finalize_event(active)
            if ev['congestion_level'] == 2 or ev['duration_sec'] >= float(min_duration_sec):
                events.append(ev)
        return events

    @staticmethod
    def _finalize_event(active):
        pts = active['points']
        return {
            'start_sec': active['start_sec'],
            'end_sec': active['end_sec'],
            'duration_sec': round(max(0.0, active['end_sec'] - active['start_sec']), 2),
            'congestion_level': active['congestion_level'],
            'avg_pcu': round(float(np.mean([p['avg_pcu'] for p in pts])), 2),
            'avg_occupancy': round(float(np.mean([p['avg_occupancy'] for p in pts])), 4),
            'avg_speed_norm': round(float(np.mean([p['avg_speed_norm'] for p in pts])), 3),
            'stopped_ratio': round(float(np.mean([p['stopped_ratio'] for p in pts])), 3),
        }
