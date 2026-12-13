import unittest
import csv
import importlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from src.models.metrics import binary_metrics
from src.data.ingest import parse_yolo
from src.data.labeling import union_area
from src.models.evaluate import report_stem, validate_evaluation
from src.models.train import require_two_classes, set_seed


class PipelineUnitTests(unittest.TestCase):
    def test_convnext_384_transform_and_binary_head(self):
        from PIL import Image
        from src.models.cnn import build_model
        from src.models.dataset import transform
        tensor = transform(img_size=384)(Image.new('RGB', (640, 360)))
        self.assertEqual(tuple(tensor.shape), (3, 384, 384))
        model = build_model('convnext_tiny', pretrained=False, freeze_backbone=True)
        self.assertEqual(model.classifier[-1].out_features, 1)
        self.assertFalse(any(p.requires_grad for p in model.features.parameters()))

    def test_metrics_and_zero_denominator(self):
        m = binary_metrics([0,0,1,1],[.1,.8,.7,.2])
        self.assertEqual(m['confusion_matrix'],dict(tn=1,fp=1,fn=1,tp=1))
        self.assertEqual(m['accuracy'],.5)
        self.assertEqual(m['recall_sensitivity'],.5)
        self.assertEqual(m['specificity'],.5)
        self.assertIsNone(binary_metrics([0],[.2])['recall_sensitivity'])
        self.assertIsNone(binary_metrics([1],[.8])['specificity'])
        self.assertIsNone(binary_metrics([1],[.8])['roc_auc'])

    def test_union_area_does_not_double_count(self):
        self.assertAlmostEqual(union_area([(.5,.5,.2,.2),(.5,.5,.2,.2)],100),.04)

    def test_night_classes_and_invalid_boxes(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'sample.txt'
            path.write_text('4 0.5 0.5 0.2 0.2\n7 0.8 0.5 0.2 0.2\n'
                            '8 0.5 0.5 0.2 0.2\n4 nan 0.5 0.2 0.2\n'
                            '4 0.9 0.5 0.4 0.2\n',encoding='utf-8')
            boxes,bad = parse_yolo(path,'archive_nighttime')
            self.assertEqual([box[0] for box in boxes],[0,3])
            self.assertEqual(bad,3)

    def test_validation_requires_both_classes(self):
        with self.assertRaisesRegex(ValueError, 'val manifest needs both classes'):
            require_two_classes([{'congestion_binary':'0'}], 'val')
        require_two_classes([{'congestion_binary':'0'},{'congestion_binary':'1'}], 'val')

    def test_report_names_are_distinct(self):
        checkpoint = Path('outputs/checkpoints/v1_test/mobilenet_v3_small/run_a/best_model.pt')
        first = report_stem('v1_test','test','mobilenet_v3_small',checkpoint)
        second = report_stem('v1_test','test','mobilenet_v3_small',checkpoint)
        self.assertNotEqual(first,second)
        self.assertIn('run_a',first)
        moved = report_stem('v1_test','test','mobilenet_v3_small',Path('folder with spaces/best_model.pt'),'qa_meta_01')
        self.assertIn('qa_meta_01',moved)
        legacy = report_stem('v1_test','test','mobilenet_v3_small',Path('folder with spaces/best_model.pt'))
        self.assertIn('folder_with_spaces',legacy)

    def test_seed_repeats_rng_and_batch_order(self):
        def sample():
            set_seed(42)
            return (random.random(),np.random.random(),torch.rand(3).tolist(),
                    torch.randperm(12,generator=torch.Generator().manual_seed(42)).tolist())
        self.assertEqual(sample(),sample())

    def test_external_test_cross_split_guard(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for split, name, ids in [('split_a','train',[1,2]),('split_b','external_test',[3])]:
                target = root/split
                target.mkdir()
                (target/'metadata.json').write_text(json.dumps({'rule_version':'v1_pcu_area'}),encoding='utf-8')
                with (target/f'{name}.csv').open('w',newline='',encoding='utf-8') as stream:
                    writer = csv.DictWriter(stream,fieldnames=['image_id'])
                    writer.writeheader()
                    writer.writerows([{'image_id':i} for i in ids])
            state = {'split_version':'split_a','rule_version':'v1_pcu_area'}
            validate_evaluation(state,'split_b','external_test','v1_pcu_area',root)
            with self.assertRaisesRegex(ValueError,'checkpoint split differs'):
                validate_evaluation(state,'split_b','test','v1_pcu_area',root)
            with (root/'split_b'/'external_test.csv').open('a',encoding='utf-8') as stream:
                stream.write('2\n')
            with self.assertRaisesRegex(ValueError,'overlaps'):
                validate_evaluation(state,'split_b','external_test','v1_pcu_area',root)
            (root/'split_a'/'train.csv').unlink()
            with self.assertRaisesRegex(ValueError,'does not exist'):
                validate_evaluation(state,'split_b','external_test','v1_pcu_area',root)

    def test_train_rejects_one_class_validation_before_checkpoint(self):
        train_module = importlib.import_module('src.models.train')
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root/'data/processed/manifests/one_class'
            manifest.mkdir(parents=True)
            (manifest/'metadata.json').write_text(json.dumps({'rule_version':'v1_pcu_area'}),encoding='utf-8')
            for name,labels in [('train',[0,1]),('val',[0])]:
                with (manifest/f'{name}.csv').open('w',newline='',encoding='utf-8') as stream:
                    writer = csv.DictWriter(stream,fieldnames=['file_path','lighting_condition','congestion_binary'])
                    writer.writeheader()
                    writer.writerows([{'file_path':'unused.jpg','lighting_condition':'daytime',
                                      'congestion_binary':label} for label in labels])
            with patch.object(train_module,'ROOT',root):
                with self.assertRaisesRegex(ValueError,'val manifest needs both classes'):
                    train_module.train('one_class',epochs=1)
            self.assertFalse((root/'outputs/checkpoints/one_class/mobilenet_v3_small/best_model.pt').exists())


if __name__ == '__main__':
    unittest.main()
