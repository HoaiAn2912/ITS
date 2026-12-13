import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from src.config import ROOT
from src.data.import_coco_drone import convert_coco_to_yolo
from src.db import connect


class E2EIntegrationTests(unittest.TestCase):
    def test_mysql_has_all_13_normalized_tables(self):
        expected = {
            'cameras', 'images', 'vehicle_classes', 'vehicle_annotations',
            'congestion_labels', 'dataset_splits', 'model_experiments',
            'camera_rois', 'inference_jobs', 'video_congestion_events',
            'videos', 'video_gt_segments', 'video_timeline_metrics',
        }
        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute('SHOW TABLES')
                tables = {list(r.values())[0] for r in cur.fetchall()}
        self.assertTrue(expected.issubset(tables), f'Missing tables: {expected - tables}')

    def test_import_coco_drone_handles_nested_zip_paths(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            nested = root / 'frames/DJI_0150-20261211-001/DJI_0150'
            nested.mkdir(parents=True)
            img = np.zeros((100, 200, 3), dtype=np.uint8)
            cv2.imwrite(str(nested / '000001.jpg'), img)
            coco = {
                'categories': [{'id': 2, 'name': 'motorcycle'}, {'id': 1, 'name': 'car'}],
                'images': [{'id': 10, 'file_name': 'DJI_0150/000001.jpg', 'width': 200, 'height': 100}],
                'annotations': [
                    {'id': 1, 'image_id': 10, 'category_id': 2, 'bbox': [20, 10, 40, 20]},
                    {'id': 2, 'image_id': 10, 'category_id': 1, 'bbox': [100, 50, 60, 30]},
                ],
            }
            coco_path = root / 'train.json'
            coco_path.write_text(json.dumps(coco), encoding='utf-8')
            out_dir = root / 'yolo_out'
            res = convert_coco_to_yolo(coco_path, root / 'frames', out_dir, split_name='train')
            self.assertEqual(res['images_exported'], 1)
            self.assertEqual(res['boxes_exported'], 2)
            self.assertTrue((out_dir / 'dataset.yaml').is_file())
            lbl_files = list((out_dir / 'labels/train').glob('*.txt'))
            self.assertEqual(len(lbl_files), 1)
            lines = lbl_files[0].read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith('0 '))
            self.assertTrue(lines[1].startswith('1 '))

    def test_report_assets_and_videos_exist(self):
        self.assertTrue((ROOT / 'docs/report/BAO_CAO_TONG_HOP_ITS.md').is_file())
        self.assertTrue((ROOT / 'docs/report/report_stats.json').is_file())
        self.assertTrue((ROOT / 'data/videos/gt.csv').is_file())


if __name__ == '__main__':
    unittest.main()
