import unittest

import numpy as np

from src.data.labeling import union_area
from src.models.hybrid_image import _rule_classify_image, extract_feature_vector, feature_vector_from_detections
from src.video.metrics import MotionMetricsTracker
from src.video.line_counter import VirtualLineCounter
from src.video.temporal import TemporalCongestionAnalyzer
from src.video.pipeline import analyze_video, resolve_preset
from src.video.evaluate_video import event_counts
from src.vision.roi import filter_detections_in_roi, load_roi, roi_occupancy_ratio, validate_polygon
from src.vision.detector import VehicleDetector
from src.vision.visualizer import draw_frame_overlay


class VisionAndVideoTests(unittest.TestCase):
    def test_roi_filtering_and_occupancy(self):
        poly = load_roi([[0.0, 0.5], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0]])
        dets = [
            {'class_id': 1, 'x_center': 0.5, 'y_center': 0.2, 'width': 0.1, 'height': 0.1},  # outside ROI (sky)
            {'class_id': 1, 'x_center': 0.5, 'y_center': 0.75, 'width': 0.5, 'height': 0.5},  # inside ROI
        ]
        kept = filter_detections_in_roi(dets, poly)
        self.assertEqual(len(kept), 1)
        occ = roi_occupancy_ratio(kept, poly, grid_size=100)
        # Box covers half of the lower-half ROI -> ~0.50 occupancy
        self.assertGreater(occ, 0.45)
        self.assertLess(occ, 0.55)

    def test_motion_metrics_stopped_vs_moving(self):
        tracker = MotionMetricsTracker(stop_speed_threshold=0.08)
        # Frame 0
        tracker.update(0.0, [
            {'track_id': 1, 'x_center': 0.3, 'y_center': 0.6, 'height': 0.1},
            {'track_id': 2, 'x_center': 0.7, 'y_center': 0.6, 'height': 0.1},
        ])
        # Frame 1 (1 second later): track 1 barely moved (stopped), track 2 moved 1.0 bbox-height
        res = tracker.update(1.0, [
            {'track_id': 1, 'x_center': 0.301, 'y_center': 0.6, 'height': 0.1},
            {'track_id': 2, 'x_center': 0.7, 'y_center': 0.7, 'height': 0.1},
        ])
        self.assertEqual(res['tracked_vehicles'], 2)
        self.assertEqual(res['speed_samples'], 2)
        self.assertAlmostEqual(res['stopped_ratio'], 0.5)
        self.assertGreater(res['avg_speed_norm'], 0.4)

    def test_virtual_line_counts_each_track_once(self):
        counter = VirtualLineCounter(line_y=0.65)
        def vehicle(track_id, bottom, class_id=1):
            return {'track_id': track_id, 'class_id': class_id,
                    'y_center': bottom - 0.05, 'height': 0.1}
        counter.update(0.0, [vehicle(3, 0.5), vehicle(4, 0.4, 0)])
        result = counter.update(2.0, [vehicle(3, 0.8), vehicle(4, 0.8, 0)])
        self.assertEqual(result['crossing_count'], 2)
        self.assertAlmostEqual(result['crossing_pcu'], 1.25)
        result = counter.update(3.0, [vehicle(3, 0.5), vehicle(4, 0.4, 0)])
        self.assertEqual(result['crossing_count'], 2)

    def test_rtsp_requires_bounded_duration_before_opening(self):
        with self.assertRaisesRegex(ValueError, 'max-seconds'):
            analyze_video('rtsp://secret:password@example.invalid/live')

    def test_event_matching_is_one_to_one(self):
        gt = [{'start_sec': 10.0, 'end_sec': 30.0}]
        pred = [{'start_sec': 10.0, 'end_sec': 30.0}, {'start_sec': 11.0, 'end_sec': 29.0}]
        self.assertEqual(event_counts(gt, pred), {'tp': 1, 'fp': 1, 'fn': 0})

    def test_temporal_hysteresis_filters_short_red_light(self):
        analyzer = TemporalCongestionAnalyzer({
            'window_sec': 5.0,
            'confirm_congested_sec': 10.0,
            'clear_congested_sec': 4.0,
            'min_occupancy_congested': 0.20,
            'min_stopped_ratio_congested': 0.45,
        })
        # 6 seconds of stopped dense traffic (< 10s confirm) -> must stay Moderate (1), not Congested (2)
        for t in range(7):
            pt = analyzer.update(float(t), pcu_score=10.0, roi_occupancy=0.35, avg_speed_norm=0.02, stopped_ratio=0.8)
            self.assertLess(pt['congestion_level'], 2)

        # Continue stopped dense traffic until t=12s (>= 10s confirm) -> transitions to Congested (2)
        for t in range(7, 13):
            pt = analyzer.update(float(t), pcu_score=10.0, roi_occupancy=0.35, avg_speed_norm=0.02, stopped_ratio=0.8)
        self.assertEqual(pt['congestion_level'], 2)
        events = analyzer.extract_events(min_level=2)
        self.assertEqual(len(events), 1)
        self.assertGreaterEqual(events[0]['start_sec'], 10.0)

    def test_feature_vector_and_rule_classifier(self):
        vec = extract_feature_vector([4, 2, 1, 0], 5.0, 0.18, 'daytime')
        self.assertEqual(vec.shape, (9,))
        lvl_free, _, _ = _rule_classify_image(1.0, 0.03)
        lvl_cong, _, _ = _rule_classify_image(14.0, 0.35)
        self.assertEqual(lvl_free, 0)
        self.assertEqual(lvl_cong, 2)

    def test_hybrid_feature_uses_same_whole_image_area_as_labels(self):
        dets = [
            {'class_id': 0, 'x_center': 0.30, 'y_center': 0.45, 'width': 0.20, 'height': 0.30},
            {'class_id': 1, 'x_center': 0.35, 'y_center': 0.50, 'width': 0.20, 'height': 0.30},
        ]
        actual = feature_vector_from_detections(dets, 'daytime')
        area = union_area([(d['x_center'], d['y_center'], d['width'], d['height']) for d in dets], 100)
        expected = extract_feature_vector([1, 1, 0, 0], 1.25, area, 'daytime')
        np.testing.assert_array_equal(actual, expected)

    def test_roi_rejects_self_intersection_and_zero_area(self):
        with self.assertRaises(ValueError):
            validate_polygon([[0, 0], [1, 1], [0, 1], [1, 0]])
        with self.assertRaises(ValueError):
            validate_polygon([[0, 0], [0.5, 0.5], [1, 1]])

    def test_four_class_detector_uses_names_not_positions(self):
        detector = VehicleDetector.__new__(VehicleDetector)
        detector.coco_to_its = {3: 0, 2: 1, 5: 2, 7: 3}
        self.assertEqual(detector._class_mapping({0: 'car', 1: 'motorbike', 2: 'truck', 3: 'bus'}),
                         {0: 1, 1: 0, 2: 3, 3: 2})
        with self.assertRaises(ValueError):
            detector._class_mapping({0: 'car', 1: 'car', 2: 'bus', 3: 'truck'})

    def test_draw_frame_overlay_returns_valid_image(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        poly = load_roi()
        dets = [{
            'class_id': 1, 'class_name': 'car', 'x1': 100, 'y1': 150, 'x2': 220, 'y2': 250,
            'confidence': 0.88, 'track_id': 7,
        }]
        stats = {
            'congestion_level': 2, 'motorbike_count': 0, 'car_count': 1, 'bus_count': 0, 'truck_count': 0,
            'total_vehicles': 1, 'pcu_score': 1.0, 'roi_occupancy': 0.25, 'avg_speed_norm': 0.05, 'stopped_ratio': 0.8,
        }
        out = draw_frame_overlay(frame, dets, poly, stats, trails={7: [(0.2, 0.5), (0.25, 0.55)]}, line_y=0.65)
        self.assertEqual(out.shape, frame.shape)

    def test_virtual_line_counter_and_presets(self):
        counter = VirtualLineCounter(line_y=0.6)
        counter.update(1.0, [{'track_id': 1, 'class_id': 1, 'y_center': 0.5}])
        res = counter.update(2.0, [{'track_id': 1, 'class_id': 1, 'y_center': 0.7}])
        self.assertEqual(res['crossed_vehicles'], 1)
        # Same track_id should not be double-counted
        res2 = counter.update(3.0, [{'track_id': 1, 'class_id': 1, 'y_center': 0.5}])
        self.assertEqual(res2['crossed_vehicles'], 1)

        drone_cfg = resolve_preset('drone')
        self.assertEqual(drone_cfg['tracker'], 'botsort.yaml')
        self.assertEqual(drone_cfg['imgsz'], 640)
        with self.assertRaises(ValueError):
            resolve_preset('invalid_preset')


if __name__ == '__main__':
    unittest.main()
