import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data import export_yolo


class _Cursor:
    def __init__(self, rows):
        self.rows = rows
        self.calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, *_args):
        self.calls += 1

    def fetchall(self):
        return self.rows if self.calls == 1 else []


class _Connection:
    def __init__(self, rows):
        self.cur = _Cursor(rows)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self):
        return self.cur


class ExportYoloTests(unittest.TestCase):
    def test_missing_source_does_not_leave_partial_dataset(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [{'split_name': 'train', 'image_id': 7, 'file_path': 'missing.jpg'}]
            dest = root / 'yolo'
            with patch.object(export_yolo, 'ROOT', root), patch.object(
                export_yolo, 'connect', return_value=_Connection(rows)
            ):
                with self.assertRaises(FileNotFoundError):
                    export_yolo.export_yolo_dataset('test_v1', dest)
            self.assertFalse(dest.exists())
            self.assertEqual(list(root.glob('.yolo.tmp-*')), [])

    def test_success_counts_written_images_and_labels(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'sample.jpg').write_bytes(b'fixture')
            rows = [{'split_name': 'train', 'image_id': 7, 'file_path': 'sample.jpg'}]
            dest = root / 'yolo'
            with patch.object(export_yolo, 'ROOT', root), patch.object(
                export_yolo, 'connect', return_value=_Connection(rows)
            ):
                result = export_yolo.export_yolo_dataset('test_v1', dest)
            self.assertEqual(result['counts'], {'train': 1, 'val': 0, 'test': 0})
            self.assertEqual(len(list((dest / 'images/train').iterdir())), 1)
            self.assertTrue((dest / 'labels/train/7_sample.txt').is_file())
            self.assertTrue((dest / 'dataset.yaml').is_file())


if __name__ == '__main__':
    unittest.main()
