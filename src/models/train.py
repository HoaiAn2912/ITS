from pathlib import Path
import json
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import ROOT, SETTINGS, safe_version
from .cnn import build_model
from .dataset import ManifestDataset
from .metrics import binary_metrics


def require_two_classes(rows, split_name):
    classes = {int(row['congestion_binary']) for row in rows}
    if classes != {0, 1}:
        raise ValueError(f'{split_name} manifest needs both classes 0 and 1; found {sorted(classes)}')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(split_version, backbone='mobilenet_v3_small', epochs=5, batch_size=32,
          max_train_samples=None, freeze_backbone=False, run_name=None, seed=None, img_size=224,
          progress_cb=None):
    if epochs <= 0 or batch_size <= 0 or (max_train_samples is not None and max_train_samples <= 0):
        raise ValueError('epochs, batch-size and max-train-samples must be positive')
    if not isinstance(img_size, int) or not 64 <= img_size <= 1024:
        raise ValueError('img_size must be an integer within [64, 1024]')
    safe_version(split_version)
    if seed is None:
        seed = int(SETTINGS['split']['seed'])
    if not isinstance(seed, int) or seed < 0 or seed > 2**32-1:
        raise ValueError('seed must be an integer between 0 and 4294967295')
    if run_name:
        safe_version(run_name)
    run_name = run_name or 'default'
    checkpoint_dir = ROOT / 'outputs/checkpoints' / split_version / backbone
    if run_name:
        checkpoint_dir /= run_name
    checkpoint = checkpoint_dir / 'best_model.pt'
    if checkpoint.exists():
        raise ValueError('checkpoint already exists; choose a new --run-name')
    folder = ROOT / 'data/processed/manifests' / split_version
    metadata = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    set_seed(seed)
    training = ManifestDataset(folder/'train.csv',train=True,max_samples=max_train_samples,seed=seed,img_size=img_size)
    validation = ManifestDataset(folder/'val.csv',img_size=img_size)
    if not training or not validation:
        raise ValueError('train/val manifest is empty')
    require_two_classes(training.rows, 'train')
    require_two_classes(validation.rows, 'val')
    labels = [int(r['congestion_binary']) for r in training.rows]
    positives = sum(labels)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(backbone,pretrained=True,freeze_backbone=freeze_backbone).to(device)
    lr = 1e-4
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(labels)-positives)/positives],device=device))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(training,batch_size=batch_size,shuffle=True,num_workers=0,generator=generator)
    val_loader = DataLoader(validation,batch_size=batch_size,shuffle=False,num_workers=0)
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    best = -1.0
    for epoch in range(epochs):
        model.train()
        losses = []
        for images,targets in train_loader:
            images = images.to(device)
            targets = targets.float().to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(images),targets)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        truth,probs = [],[]
        with torch.no_grad():
            for images,targets in val_loader:
                probs.extend(torch.sigmoid(model(images.to(device))).cpu().flatten().tolist())
                truth.extend(targets.tolist())
        metrics = binary_metrics(truth,probs)
        score = metrics['f1_score']
        if score is None:
            raise ValueError('val F1 is undefined; no checkpoint saved')
        msg = (f'epoch={epoch+1}/{epochs} loss={sum(losses)/len(losses):.4f} '
               f'val_acc={metrics["accuracy"]:.4f} val_recall={metrics["recall_sensitivity"]:.4f} '
               f'val_spec={metrics["specificity"]:.4f} val_f1={score:.4f}')
        print(msg, flush=True)
        if progress_cb:
            progress_cb(epoch + 1, epochs, msg)
        if score > best:
            best = score
            torch.save({'state_dict':model.state_dict(),'backbone':backbone,'split_version':split_version,
                        'rule_version':metadata['rule_version'],'epoch':epoch+1,'val_metrics':metrics,
                        'run_name':run_name,'seed':seed,'epochs':epochs,'batch_size':batch_size,
                        'lr':lr,'freeze_backbone':freeze_backbone,'max_train_samples':max_train_samples,
                        'img_size':img_size,
                        'train_samples':len(training),'val_samples':len(validation)},checkpoint)
    if not checkpoint.is_file():
        raise RuntimeError('training finished without a checkpoint')
    return checkpoint
