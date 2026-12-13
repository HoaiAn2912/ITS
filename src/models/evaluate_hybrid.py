"""End-to-end image evaluation on an independent, human-verified test split."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from ..config import ROOT, safe_version
from ..db import connect
from ..vision.detector import VehicleDetector
from .hybrid_image import FEATURE_SCHEMA, analyze_image
from .metrics import binary_metrics
from .evaluate import manifest_ids


def evaluate_hybrid(split_version, hybrid_checkpoint, weights=None, eval_split='external_test'):
    safe_version(split_version)
    if eval_split != 'external_test':
        raise ValueError('hybrid end-to-end evaluation requires external_test')
    state = torch.load(hybrid_checkpoint, map_location='cpu', weights_only=True)
    if state.get('feature_schema') != FEATURE_SCHEMA:
        raise ValueError('hybrid checkpoint feature schema is incompatible')
    train_split = state['split_version']
    manifests = ROOT / 'data/processed/manifests'
    eval_dir = manifests / split_version
    metadata = json.loads((eval_dir / 'metadata.json').read_text(encoding='utf-8'))
    if metadata['rule_version'] != state['rule_version']:
        raise ValueError('rule version differs between checkpoint and evaluation split')
    train_ids = manifest_ids(manifests / train_split / 'train.csv')
    eval_path = eval_dir / 'external_test.csv'
    eval_ids = manifest_ids(eval_path)
    if not eval_ids or train_ids & eval_ids:
        raise ValueError('external_test is empty or overlaps training images')
    with eval_path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if any(row['dataset_source'] != 'image_ds' for row in rows):
        raise ValueError('external_test must contain only independently reviewed DS images')
    placeholders = ','.join(['%s'] * len(eval_ids))
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f'SELECT image_id, congestion_binary, congestion_level, label_source '
                f'FROM congestion_labels WHERE rule_version=%s AND image_id IN ({placeholders})',
                [state['rule_version'], *sorted(eval_ids)],
            )
            labels = {int(r['image_id']): r for r in cur.fetchall()}
    if len(labels) != len(eval_ids) or any(r['label_source'] != 'manual_verified' for r in labels.values()):
        raise ValueError('external_test contains images without manual_verified labels')
    for row in rows:
        label = labels[int(row['image_id'])]
        if int(row['congestion_binary']) != int(label['congestion_binary']):
            raise ValueError('external_test manifest labels differ from reviewed DB labels')

    detector = VehicleDetector(weights=weights)
    truth_binary, scores, truth_level, pred_level = [], [], [], []
    per_image = []
    for row in rows:
        image_path = (ROOT / row['file_path']).resolve()
        if not image_path.is_relative_to(ROOT.resolve()):
            raise ValueError('external_test image path escapes project root')
        result = analyze_image(image_path, hybrid_checkpoint=hybrid_checkpoint, detector=detector)
        image_id = int(row['image_id'])
        label = labels[image_id]
        truth_binary.append(int(label['congestion_binary']))
        truth_level.append(int(label['congestion_level']))
        scores.append(float(result['score_level_2']))
        pred_level.append(int(result['congestion_level']))
        per_image.append({
            'image_id': image_id, 'truth_level': truth_level[-1],
            'predicted_level': pred_level[-1], 'score_level_2': scores[-1],
        })
    confusion = [[0] * 3 for _ in range(3)]
    for truth, pred in zip(truth_level, pred_level):
        confusion[truth][pred] += 1
    report = {
        'checkpoint': str(hybrid_checkpoint), 'detector_weights': detector.weights,
        'train_split_version': train_split, 'eval_split_version': split_version,
        'eval_split': eval_split, 'rule_version': state['rule_version'],
        'n': len(rows), 'binary_metrics': binary_metrics(truth_binary, scores),
        'three_class_confusion_matrix': confusion,
        'three_class_accuracy': float(np.mean(np.asarray(truth_level) == np.asarray(pred_level))),
        'per_image': per_image,
        'limitation': 'Image labels are independent, but sample size and detector domain shift must be reported.',
    }
    out = ROOT / 'outputs/reports'
    out.mkdir(parents=True, exist_ok=True)
    stem = f'hybrid_external_{split_version}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}'
    json_path, md_path = out / f'{stem}.json', out / f'{stem}.md'
    report['report_json'], report['report_markdown'] = str(json_path), str(md_path)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    md_path.write_text(
        '# Hybrid external evaluation\n\n'
        + '\n'.join(f'- {key}: {value}' for key, value in report.items() if key != 'per_image') + '\n',
        encoding='utf-8',
    )
    return report
