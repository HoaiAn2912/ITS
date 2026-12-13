import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from src.app import server as app_server
from src.vision.roi import get_active_roi, save_camera_roi


class AppApiAndRoiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self._patch_run_dir = patch.object(app_server, 'RUN_DIR', self.tmp_dir)
        self._patch_run_dir.start()
        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), app_server.make_handler())
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self._patch_run_dir.stop()
        self.tmp.cleanup()

    def _request(self, method, path, body=None, headers=None):
        conn = HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, data, dict(resp.getheaders())
        finally:
            conn.close()

    def test_index_html_served(self):
        status, data, _ = self._request('GET', '/')
        self.assertEqual(status, 200)
        self.assertIn(b'ITS', data)

    def test_unknown_job_returns_404(self):
        status, data, _ = self._request('GET', '/api/jobs/nonexistent_id')
        self.assertEqual(status, 404)
        self.assertIn('error', json.loads(data.decode('utf-8')))

    def test_outputs_rejects_path_traversal(self):
        status, _, _ = self._request('GET', '/outputs/../../.env')
        self.assertEqual(status, 404)

    def test_output_range_supports_video_seeking(self):
        (self.tmp_dir / 'clip.mp4').write_bytes(b'abcdefghij')
        status, data, headers = self._request(
            'GET', '/outputs/clip.mp4', headers={'Range': 'bytes=3-6'},
        )
        self.assertEqual(status, 206)
        self.assertEqual(data, b'defg')
        self.assertEqual(headers['Content-Range'], 'bytes 3-6/10')

    def test_analyze_image_invalid_roi_returns_400(self):
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        ok, buf = cv2.imencode('.jpg', img)
        self.assertTrue(ok)
        status, data, _ = self._request(
            'POST',
            '/api/analyze/image?roi=not_json',
            body=buf.tobytes(),
            headers={'X-Filename': 'sample.jpg'},
        )
        self.assertEqual(status, 400)
        self.assertIn('invalid roi', json.loads(data.decode('utf-8'))['error'])

    def test_video_invalid_numbers_return_400_without_starting_job(self):
        for query in ('fps=NaN', 'fps=0', 'confirm_sec=inf'):
            status, data, _ = self._request(
                'POST', '/api/analyze/video?' + query,
                body=b'not a video', headers={'X-Filename': 'sample.mp4'},
            )
            self.assertEqual(status, 400)
            self.assertIn('error', json.loads(data.decode('utf-8')))

    def test_self_intersecting_roi_returns_400(self):
        roi = '%5B%5B0%2C0%5D%2C%5B1%2C1%5D%2C%5B0%2C1%5D%2C%5B1%2C0%5D%5D'
        status, data, _ = self._request(
            'POST', '/api/analyze/image?roi=' + roi,
            body=b'x', headers={'X-Filename': 'sample.jpg'},
        )
        self.assertEqual(status, 400)
        self.assertIn('invalid roi', json.loads(data.decode('utf-8'))['error'])

    def test_camera_roi_post_validates_and_returns_saved_polygon(self):
        polygon = [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]
        with patch.object(app_server, 'save_camera_roi', return_value={
            'roi_id': 5, 'camera_id': 2, 'roi_name': 'default_road', 'polygon': polygon,
        }) as save:
            status, data, _ = self._request(
                'POST', '/api/cameras/2/roi',
                body=json.dumps({'polygon': polygon}),
                headers={'Content-Type': 'application/json'},
            )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)['roi_id'], 5)
        save.assert_called_once()

    def test_history_reports_database_unavailable_as_503(self):
        with patch.object(app_server, 'connect', side_effect=OSError('offline')):
            status, data, _ = self._request('GET', '/api/history')
        self.assertEqual(status, 503)
        self.assertIn('history unavailable', json.loads(data)['error'])

    def test_video_preview_extracts_first_frame_for_browser(self):
        source = self.tmp_dir / 'input.mp4'
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 5.0, (64, 48))
        self.assertTrue(writer.isOpened())
        writer.write(np.full((48, 64, 3), 120, dtype=np.uint8))
        writer.release()
        status, data, _ = self._request(
            'POST', '/api/preview/video', body=source.read_bytes(),
            headers={'X-Filename': 'input.mp4'},
        )
        self.assertEqual(status, 200)
        preview_url = json.loads(data)['preview_url']
        image_status, image_data, _ = self._request('GET', preview_url)
        self.assertEqual(image_status, 200)
        self.assertIsNotNone(cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR))

    def test_analyze_image_endpoint_success_and_output_serving(self):
        img = np.zeros((180, 320, 3), dtype=np.uint8)
        ok, buf = cv2.imencode('.jpg', img)
        self.assertTrue(ok)
        fake_result = {
            'image': 'in.jpg',
            'model_version': 'mock',
            'congestion_level': 1,
            'congestion_label': 'MODERATE',
            'is_congested': False,
            'probability': 0.42,
            'total_vehicles': 5,
            'pcu_score': 4.5,
            'roi_occupancy': 0.16,
        }

        def fake_analyze(in_path, weights=None, roi=None, hybrid_checkpoint=None,
                         save_vis=None, save_db=False, db_optional=False):
            Path(save_vis).write_bytes(buf.tobytes())
            return dict(fake_result)

        with patch.object(app_server, 'analyze_image', side_effect=fake_analyze):
            status, data, _ = self._request(
                'POST',
                '/api/analyze/image',
                body=buf.tobytes(),
                headers={'X-Filename': 'test_cam.jpg'},
            )
        self.assertEqual(status, 200)
        payload = json.loads(data.decode('utf-8'))
        self.assertEqual(payload['congestion_level'], 1)
        self.assertTrue(payload['output_url'].startswith('/outputs/'))

        img_status, img_bytes, _ = self._request('GET', payload['output_url'])
        self.assertEqual(img_status, 200)
        self.assertGreater(len(img_bytes), 0)

    def test_camera_roi_validation_guards(self):
        with self.assertRaises(ValueError):
            save_camera_roi(0, [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]])
        with self.assertRaises(ValueError):
            save_camera_roi(1, [[0.1, 0.1], [0.9, 0.1]])  # < 3 points
        with self.assertRaises(ValueError):
            get_active_roi(-1)

    def test_report_figures_rejects_traversal_and_train_validates_config(self):
        status, _, _ = self._request('GET', '/report-figures/../../.env')
        self.assertEqual(status, 404)
        status, data, _ = self._request(
            'POST', '/api/train',
            body=json.dumps({'model_type': 'bad_model', 'epochs': 5}),
            headers={'Content-Type': 'application/json'},
        )
        self.assertEqual(status, 400)
        self.assertIn('invalid train config', json.loads(data)['error'])

    def test_train_endpoint_tracks_progress_to_100_percent(self):
        def fake_train_hybrid(split_version, rule_version, epochs, seed, run_name, progress_cb=None):
            if progress_cb:
                progress_cb(1, epochs, 'Epoch 1/2')
                progress_cb(2, epochs, 'Epoch 2/2')
            return {'checkpoint': 'mock.pt', 'test_binary_congested': {'accuracy': 0.95, 'recall_sensitivity': 0.9, 'f1_score': 0.88, 'roc_auc': 0.98}}

        with patch.object(app_server, 'train_hybrid_classifier', side_effect=fake_train_hybrid):
            status, data, _ = self._request(
                'POST', '/api/train',
                body=json.dumps({'model_type': 'hybrid_mlp', 'split_version': 'v1_full', 'epochs': 2, 'run_name': 'ut_run'}),
                headers={'Content-Type': 'application/json'},
            )
            self.assertEqual(status, 202)
            job_id = json.loads(data)['job_id']
            for _ in range(30):
                st_code, st_data, _ = self._request('GET', f'/api/train/{job_id}')
                self.assertEqual(st_code, 200)
                st = json.loads(st_data)
                if st['status'] == 'completed':
                    break
                import time
                time.sleep(0.05)
        self.assertEqual(st['status'], 'completed')
        self.assertEqual(st['progress'], 100.0)
        self.assertEqual(st['current_epoch'], 2)


if __name__ == '__main__':
    unittest.main()
