import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.video import evaluate_video as evaluator


class VideoEvaluationTests(unittest.TestCase):
    def test_labeled_intervals_produce_frame_and_event_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'clip.mp4').write_bytes(b'fixture')
            manifest = root / 'gt.csv'
            manifest.write_text(
                'video_path,start_sec,end_sec,congestion_level,scenario\n'
                'clip.mp4,0,2,0,free_flow\n'
                'clip.mp4,2,5,2,jam\n', encoding='utf-8',
            )
            fake_result = {
                'duration_sec': 4.0,
                'timeline': [
                    {'timestamp_sec': float(t), 'congestion_level': 0 if t < 2 else 2}
                    for t in range(5)
                ],
                'congestion_events': [{'start_sec': 2.0, 'end_sec': 5.0}],
            }
            with patch.object(evaluator, 'ROOT', root), patch.object(
                evaluator, 'analyze_video', return_value=fake_result
            ) as analyze:
                report = evaluator.evaluate_video(manifest)
            self.assertEqual(report['frames_evaluated'], 5)
            self.assertEqual(report['frame_macro_f1'], 1.0)
            self.assertEqual(report['event_f1'], 1.0)
            self.assertIsNone(report['red_light_false_alarm_rate'])
            self.assertTrue(Path(report['report_json']).is_file())
            self.assertTrue(analyze.call_args.kwargs['full_timeline'])


if __name__ == '__main__':
    unittest.main()
