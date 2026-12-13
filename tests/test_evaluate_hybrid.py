import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.models import evaluate_hybrid as evaluator
from src.models.hybrid_image import FEATURE_SCHEMA


class HybridExternalEvaluationTests(unittest.TestCase):
    def test_rejects_overlap_with_training_before_detector_or_db(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train_dir = root / 'data/processed/manifests/v1_full'
            gold_dir = root / 'data/processed/manifests/v2_gold'
            train_dir.mkdir(parents=True)
            gold_dir.mkdir(parents=True)
            (train_dir / 'train.csv').write_text('image_id\n1\n', encoding='utf-8')
            (gold_dir / 'external_test.csv').write_text(
                'image_id,file_path,dataset_source,congestion_binary\n'
                '1,data/image/ds/000001.png,image_ds,0\n', encoding='utf-8',
            )
            (gold_dir / 'metadata.json').write_text(json.dumps({'rule_version': 'v1_pcu_area'}), encoding='utf-8')
            state = {'feature_schema': FEATURE_SCHEMA, 'split_version': 'v1_full', 'rule_version': 'v1_pcu_area'}
            with patch.object(evaluator, 'ROOT', root), patch.object(evaluator.torch, 'load', return_value=state):
                with self.assertRaisesRegex(ValueError, 'overlaps'):
                    evaluator.evaluate_hybrid('v2_gold', 'fake.pt')


if __name__ == '__main__':
    unittest.main()
