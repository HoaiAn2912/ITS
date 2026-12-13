import json
import csv
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
from torch.utils.data import DataLoader

from ..config import ROOT, safe_version
from ..db import connect
from .cnn import build_model
from .dataset import ManifestDataset
from .metrics import binary_metrics


def report_stem(split_version, eval_split, backbone, checkpoint, run_name=None):
    """Unique, human-readable artifact name for one evaluation run."""
    run_name = report_stem_run_name({'run_name':run_name,'backbone':backbone},checkpoint)
    safe_version(backbone)
    safe_version(run_name)
    moment = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    return f'{split_version}_{eval_split}_{backbone}_{run_name}_{moment}_{uuid4().hex[:8]}'


def manifest_ids(path):
    try:
        with Path(path).open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or 'image_id' not in reader.fieldnames:
                raise ValueError(f'manifest missing image_id: {path}')
            ids = set()
            for row in reader:
                try:
                    image_id = int(row['image_id'])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'invalid image_id in manifest: {path}') from exc
                if image_id <= 0:
                    raise ValueError(f'invalid image_id in manifest: {path}')
                ids.add(image_id)
            return ids
    except FileNotFoundError as exc:
        raise ValueError(f'manifest does not exist: {path}') from exc


def validate_evaluation(state, split_version, eval_split, rule_version, manifests_root):
    train_split = state['split_version']
    if eval_split == 'test' and train_split != split_version:
        raise ValueError('checkpoint split differs from requested split')
    if state['rule_version'] != rule_version:
        raise ValueError('checkpoint rule version differs from requested rule version')
    metadata_path = manifests_root / split_version / 'metadata.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if metadata['rule_version'] != rule_version:
        raise ValueError('evaluation split rule version differs from checkpoint rule version')
    if eval_split == 'external_test':
        train_ids = manifest_ids(manifests_root / train_split / 'train.csv')
        external_ids = manifest_ids(manifests_root / split_version / 'external_test.csv')
        if train_ids & external_ids:
            raise ValueError('external_test overlaps checkpoint training images')


def evaluate(checkpoint, split_version, eval_split='test', rule_version='v1_pcu_area', batch_size=32):
    safe_version(split_version)
    if eval_split not in ('test','external_test'):
        raise ValueError('eval-split must be test or external_test')
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    manifests_root = ROOT/'data/processed/manifests'
    validate_evaluation(state,split_version,eval_split,rule_version,manifests_root)
    data = ManifestDataset(manifests_root/split_version/f'{eval_split}.csv', img_size=int(state.get('img_size', 224)))
    if not data:
        raise ValueError('evaluation manifest is empty')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(state['backbone'],pretrained=False).to(device)
    model.load_state_dict(state['state_dict'])
    model.eval()
    truth, probs = [],[]
    with torch.no_grad():
        for images,targets in DataLoader(data,batch_size=batch_size,num_workers=0):
            probs.extend(torch.sigmoid(model(images.to(device))).cpu().flatten().tolist())
            truth.extend(targets.tolist())
    metrics = binary_metrics(truth,probs)
    groups = defaultdict(lambda: ([],[]))
    for row,y,p in zip(data.rows,truth,probs):
        pair = groups[row['lighting_condition']]
        pair[0].append(y); pair[1].append(p)
    breakdown = {name:binary_metrics(*pair) for name,pair in groups.items()}
    run_name = report_stem_run_name(state, checkpoint)
    report = dict(checkpoint=str(checkpoint),split_version=split_version,
                  train_split_version=state['split_version'],eval_split_version=split_version,
                  run_name=run_name,rule_version=rule_version,img_size=int(state.get('img_size', 224)),
                  eval_split=eval_split,n=len(data),metrics=metrics,breakdown=breakdown,
                  limitation='v1_pcu_area is a single-frame density proxy, not verified future congestion')
    folder = ROOT/'outputs/reports'
    folder.mkdir(parents=True,exist_ok=True)
    stem = report_stem(split_version,eval_split,state['backbone'],checkpoint,run_name)
    json_path, markdown_path = folder/f'{stem}.json', folder/f'{stem}.md'
    report['report_json'] = str(json_path)
    report['report_markdown'] = str(markdown_path)
    with json_path.open('x',encoding='utf-8') as stream:
        stream.write(json.dumps(report,indent=2,ensure_ascii=False))
    with markdown_path.open('x',encoding='utf-8') as stream:
        stream.write('# Evaluation\n\n'+
            f'- train_split_version: {state["split_version"]}\n'
            f'- eval_split_version: {split_version}\n'
            f'- eval_split: {eval_split}\n'
            f'- run_name: {run_name}\n\n'+
            '\n'.join(f'- {k}: {v}' for k,v in metrics.items())+'\n\n## By lighting\n\n'+
            '\n'.join(f'- {k}: {v}' for k,v in breakdown.items())+'\n')
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('INSERT INTO model_experiments(experiment_name,backbone,split_version,rule_version,'
                        'hyperparams_json,eval_split,accuracy,recall_sensitivity,specificity,precision_score,'
                        'f1_score,roc_auc,confusion_matrix_json,breakdown_json,checkpoint_path) '
                        'VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)',
                        (f'{state["backbone"]}_{state["split_version"]}_{run_name}',state['backbone'],split_version,rule_version,
                         json.dumps({key:state.get(key) for key in ('epoch','run_name','seed','epochs','batch_size','img_size',
                                    'lr','freeze_backbone','max_train_samples','train_samples','val_samples')} |
                                    {'train_split_version':state['split_version'],'eval_split_version':split_version,
                                     'report_json':str(json_path),'report_markdown':str(markdown_path)}),eval_split,metrics['accuracy'],
                         metrics['recall_sensitivity'],metrics['specificity'],metrics['precision_score'],
                         metrics['f1_score'],metrics['roc_auc'],json.dumps(metrics['confusion_matrix']),
                         json.dumps(breakdown),str(checkpoint)))
        conn.commit()
    return report


def report_stem_run_name(state, checkpoint):
    name = state.get('run_name')
    if name is None:
        parent = Path(checkpoint).parent.name
        name = parent if parent != state['backbone'] else 'default'
    name = re.sub(r'[^A-Za-z0-9_-]', '_', str(name))[:64]
    return name if name and name[0].isalnum() else 'default'
