import json
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from ..config import INFERENCE_SETTINGS, ROOT, SETTINGS, safe_version
from ..db import connect
from ..vision.detector import PCU_WEIGHTS, VehicleDetector
from ..vision.roi import filter_detections_in_roi, load_roi, roi_occupancy_ratio
from ..vision.visualizer import LEVEL_META, draw_frame_overlay
from .metrics import binary_metrics

FEATURE_SCHEMA = 'whole_image_pcu_union_v1'
FEATURE_NAMES = (
    'motorbike_count', 'car_count', 'bus_count', 'truck_count', 'total_vehicles',
    'pcu_score', 'whole_image_bbox_union_ratio', 'is_night', 'pcu_per_vehicle',
)


def _imread_unicode(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'failed to decode image: {path}')
    return img


def _imwrite_unicode(path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or '.jpg'
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f'failed to encode output image: {path}')
    buf.tofile(str(path))


class TabularCongestionMLP(nn.Module):
    def __init__(self, in_features=9, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def extract_feature_vector(counts, pcu_score, occupancy, lighting_condition):
    total = int(sum(counts))
    is_night = 1.0 if lighting_condition == 'nighttime' else 0.0
    pcu_per_veh = float(pcu_score / total) if total > 0 else 0.0
    return np.asarray(
        [
            float(counts[0]),
            float(counts[1]),
            float(counts[2]),
            float(counts[3]),
            float(total),
            float(pcu_score),
            float(occupancy),
            is_night,
            pcu_per_veh,
        ],
        dtype=np.float32,
    )


def feature_vector_from_detections(detections, lighting_condition):
    """Use the same whole-image union-area definition as compute-labels."""
    counts = [sum(d['class_id'] == k for d in detections) for k in range(4)]
    pcu = float(sum(counts[k] * PCU_WEIGHTS[k] for k in range(4)))
    area = roi_occupancy_ratio(
        detections, None, grid_size=int(SETTINGS['labeling']['grid_size'])
    )
    return extract_feature_vector(counts, pcu, area, lighting_condition)


def _macro_f1(y_true, y_pred, num_classes=3):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    f1s = []
    for c in range(num_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append(2 * tp / denom)
    return float(np.mean(f1s)) if f1s else 0.0


def train_hybrid_classifier(split_version='v1_full', rule_version='v1_pcu_area', epochs=25, seed=42, run_name='default', progress_cb=None):
    """Train a fast 3-class PyTorch MLP on detector-derived traffic features stored in MySQL."""
    safe_version(split_version)
    safe_version(rule_version)
    safe_version(run_name)
    if int(epochs) < 1:
        raise ValueError('epochs must be positive')
    ckpt_path = ROOT / 'outputs/checkpoints' / split_version / 'hybrid_mlp' / run_name / 'best_hybrid.pt'
    if ckpt_path.exists():
        raise FileExistsError(f'hybrid checkpoint already exists: {ckpt_path}')
    torch.manual_seed(seed)
    np.random.seed(seed)

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT s.split_name, s.image_id, l.motorbike_count, l.car_count, l.bus_count, l.truck_count, "
                "l.total_vehicles, l.pcu_score, l.bbox_area_ratio, l.congestion_level, l.congestion_binary, "
                "i.lighting_condition, i.dataset_source, i.file_hash_sha256 "
                "FROM dataset_splits s "
                "JOIN congestion_labels l ON l.image_id = s.image_id AND l.rule_version = %s "
                "JOIN images i ON i.image_id = s.image_id "
                "WHERE s.split_version = %s AND s.split_name IN ('train','val','test') "
                "ORDER BY s.split_name, s.image_id",
                (rule_version, split_version),
            )
            rows = cur.fetchall()
    if not rows:
        raise ValueError(f'no feature rows found for split={split_version}, rule={rule_version}')
    snapshot_json = json.dumps(rows, ensure_ascii=False, sort_keys=True, default=str, separators=(',', ':'))
    snapshot_sha256 = hashlib.sha256(snapshot_json.encode('utf-8')).hexdigest()

    splits = {'train': ([], []), 'val': ([], []), 'test': ([], [])}
    for r in rows:
        vec = extract_feature_vector(
            [r['motorbike_count'], r['car_count'], r['bus_count'], r['truck_count']],
            r['pcu_score'],
            r['bbox_area_ratio'],
            r['lighting_condition'],
        )
        splits[r['split_name']][0].append(vec)
        splits[r['split_name']][1].append(int(r['congestion_level']))

    if not splits['train'][0] or not splits['val'][0]:
        raise ValueError('train and val splits must be non-empty')

    x_train = np.stack(splits['train'][0])
    y_train = np.asarray(splits['train'][1], dtype=np.int64)
    x_val = np.stack(splits['val'][0])
    y_val = np.asarray(splits['val'][1], dtype=np.int64)

    mean = x_train.mean(axis=0)
    std = np.where(x_train.std(axis=0) < 1e-6, 1.0, x_train.std(axis=0))

    xt = torch.from_numpy((x_train - mean) / std)
    yt = torch.from_numpy(y_train)
    xv = torch.from_numpy((x_val - mean) / std)

    class_counts = np.bincount(y_train, minlength=3).astype(np.float32)
    weights = np.where(class_counts > 0, len(y_train) / (3.0 * np.maximum(class_counts, 1.0)), 1.0)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))

    model = TabularCongestionMLP(in_features=x_train.shape[1], num_classes=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    best_f1 = -1.0
    best_state = None
    batch_size = 256
    total_epochs = int(epochs)
    for ep in range(1, total_epochs + 1):
        model.train()
        perm = torch.randperm(len(xt))
        ep_losses = []
        for start in range(0, len(xt), batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(xt[idx]), yt[idx])
            loss.backward()
            optimizer.step()
            ep_losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            val_preds = model(xv).argmax(dim=1).numpy()
        val_f1 = _macro_f1(y_val, val_preds, 3)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if progress_cb:
            avg_loss = sum(ep_losses) / max(1, len(ep_losses))
            progress_cb(ep, total_epochs, f'Epoch {ep}/{total_epochs} — loss={avg_loss:.4f}, val_macro_f1={val_f1:.4f}')

    model.load_state_dict(best_state)
    model.eval()

    eval_summary = {'val_macro_f1': round(best_f1, 4)}
    if splits['test'][0]:
        x_test = np.stack(splits['test'][0])
        y_test = np.asarray(splits['test'][1], dtype=np.int64)
        with torch.no_grad():
            probs = torch.softmax(model(torch.from_numpy((x_test - mean) / std)), dim=1).numpy()
        preds = probs.argmax(axis=1)
        eval_summary['test_accuracy_3class'] = round(float((preds == y_test).mean()), 4)
        eval_summary['test_macro_f1_3class'] = round(_macro_f1(y_test, preds, 3), 4)
        eval_summary['test_binary_congested'] = binary_metrics((y_test == 2).astype(int), probs[:, 2])

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path = ckpt_path.parent / 'features_snapshot.json'
    if snapshot_path.exists():
        raise FileExistsError(f'hybrid feature snapshot already exists: {snapshot_path}')
    snapshot_path.write_text(snapshot_json, encoding='utf-8')
    torch.save(
        {
            'state_dict': best_state,
            'mean': mean.tolist(),
            'std': std.tolist(),
            'split_version': split_version,
            'rule_version': rule_version,
            'run_name': run_name,
            'feature_schema': FEATURE_SCHEMA,
            'feature_names': FEATURE_NAMES,
            'grid_size': int(SETTINGS['labeling']['grid_size']),
            'seed': int(seed),
            'epochs': int(epochs),
            'snapshot_sha256': snapshot_sha256,
            'snapshot_path': str(snapshot_path),
            'metrics': eval_summary,
        },
        ckpt_path,
    )

    reports_dir = ROOT / 'outputs/reports'
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_json = reports_dir / f'hybrid_mlp_{split_version}_{run_name}_test.json'
    report_md = reports_dir / f'hybrid_mlp_{split_version}_{run_name}_test.md'
    bin_m = eval_summary.get('test_binary_congested') or {}
    payload = {
        'checkpoint': str(ckpt_path),
        'split_version': split_version,
        'rule_version': rule_version,
        'run_name': run_name,
        'feature_schema': FEATURE_SCHEMA,
        'snapshot_sha256': snapshot_sha256,
        'snapshot_path': str(snapshot_path),
        'train_samples': len(y_train),
        'val_samples': len(y_val),
        'epochs': int(epochs),
        'seed': int(seed),
        **eval_summary,
    }
    report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    md_lines = [
        f'# Hybrid MLP Evaluation ({split_version})',
        '',
        f'- train_samples: {len(y_train)}',
        f'- val_samples: {len(y_val)}',
        f'- val_macro_f1: {eval_summary.get("val_macro_f1")}',
        f'- test_accuracy_3class: {eval_summary.get("test_accuracy_3class")}',
        f'- test_macro_f1_3class: {eval_summary.get("test_macro_f1_3class")}',
        '',
        '## Binary Congested (Level 2 vs 0/1)',
        f'- accuracy: {bin_m.get("accuracy")}',
        f'- recall_sensitivity: {bin_m.get("recall_sensitivity")}',
        f'- specificity: {bin_m.get("specificity")}',
        f'- precision_score: {bin_m.get("precision_score")}',
        f'- f1_score: {bin_m.get("f1_score")}',
        f'- roc_auc: {bin_m.get("roc_auc")}',
        f'- confusion_matrix: {bin_m.get("confusion_matrix")}',
    ]
    report_md.write_text('\n'.join(md_lines) + '\n', encoding='utf-8')

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO model_experiments(experiment_name, backbone, split_version, rule_version, "
                "hyperparams_json, eval_split, accuracy, recall_sensitivity, specificity, precision_score, "
                "f1_score, roc_auc, confusion_matrix_json, breakdown_json, checkpoint_path) "
                "VALUES (%s, 'hybrid_mlp', %s, %s, %s, 'test', %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    f'hybrid_mlp_{split_version}_{run_name}_seed{seed}',
                    split_version,
                    rule_version,
                    json.dumps(
                        {
                            'epochs': int(epochs),
                            'seed': int(seed),
                            'run_name': run_name,
                            'feature_schema': FEATURE_SCHEMA,
                            'feature_names': FEATURE_NAMES,
                            'grid_size': int(SETTINGS['labeling']['grid_size']),
                            'snapshot_sha256': snapshot_sha256,
                            'snapshot_path': str(snapshot_path),
                            'train_samples': len(y_train),
                            'val_samples': len(y_val),
                            'report_json': str(report_json),
                            'report_markdown': str(report_md),
                        },
                        ensure_ascii=False,
                    ),
                    bin_m.get('accuracy'),
                    bin_m.get('recall_sensitivity'),
                    bin_m.get('specificity'),
                    bin_m.get('precision_score'),
                    bin_m.get('f1_score'),
                    bin_m.get('roc_auc'),
                    json.dumps(bin_m.get('confusion_matrix')) if bin_m.get('confusion_matrix') else None,
                    json.dumps(
                        {
                            'val_macro_f1': eval_summary.get('val_macro_f1'),
                            'test_accuracy_3class': eval_summary.get('test_accuracy_3class'),
                            'test_macro_f1_3class': eval_summary.get('test_macro_f1_3class'),
                        },
                        ensure_ascii=False,
                    ),
                    str(ckpt_path),
                ),
            )
            payload['experiment_id'] = cur.lastrowid
        conn.commit()
    payload['report_json'] = str(report_json)
    payload['report_markdown'] = str(report_md)
    return payload


def _rule_classify_image(pcu_score, roi_occupancy, total_vehicles=None):
    cfg = INFERENCE_SETTINGS.get('image_congestion', {})
    cong_pcu = float(cfg.get('congested_pcu', 9.0))
    cong_occ = float(cfg.get('congested_occupancy', 0.28))
    mod_pcu = float(cfg.get('moderate_pcu', 4.5))
    mod_occ = float(cfg.get('moderate_occupancy', 0.14))

    veh_ok_cong = True if total_vehicles is None else (int(total_vehicles) >= 6)
    veh_ok_mod = True if total_vehicles is None else (int(total_vehicles) >= 3)

    score = max(pcu_score / max(cong_pcu, 1e-3), roi_occupancy / max(cong_occ, 1e-3))
    prob_cong = float(1.0 / (1.0 + np.exp(-3.0 * (score - 0.95))))
    if veh_ok_cong and ((pcu_score >= cong_pcu and roi_occupancy >= mod_occ) or (roi_occupancy >= cong_occ and pcu_score >= mod_pcu)):
        level = 2
    elif veh_ok_mod and (pcu_score >= mod_pcu or roi_occupancy >= mod_occ):
        level = 1
    else:
        level = 0
        prob_cong = min(prob_cong, 0.25)
    return level, prob_cong, None


def _mlp_classify_image(checkpoint_path, feat_vec):
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if state.get('feature_schema') != FEATURE_SCHEMA:
        raise ValueError('hybrid checkpoint feature schema is incompatible; retrain the model')
    if int(state.get('grid_size', -1)) != int(SETTINGS['labeling']['grid_size']):
        raise ValueError('hybrid checkpoint grid size is incompatible; retrain the model')
    model = TabularCongestionMLP(in_features=len(feat_vec), num_classes=3)
    model.load_state_dict(state['state_dict'])
    model.eval()
    mean = np.asarray(state['mean'], dtype=np.float32)
    std = np.asarray(state['std'], dtype=np.float32)
    x = torch.from_numpy((feat_vec - mean) / std).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).squeeze(0).numpy()
    level = int(np.argmax(probs))
    return level, float(probs[2]), [round(float(p), 4) for p in probs]


def _cnn_predict_prob(cnn_checkpoint, frame_bgr):
    from PIL import Image
    from .cnn import build_model
    from .dataset import transform

    state = torch.load(cnn_checkpoint, map_location='cpu', weights_only=True)
    img_size = int(state.get('img_size', 224))
    model = build_model(state['backbone'], pretrained=False)
    model.load_state_dict(state['state_dict'])
    model.eval()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = transform(img_size=img_size)(pil_img).unsqueeze(0)
    with torch.no_grad():
        return float(torch.sigmoid(model(tensor)).item())


def analyze_image(
    image_path,
    weights=None,
    roi=None,
    hybrid_checkpoint=None,
    cnn_checkpoint=None,
    ensemble_weight=0.7,
    save_vis=None,
    save_db=False,
    db_optional=False,
    camera_id=None,
    detector=None,
    preset=None,
    imgsz=None,
):
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f'image not found: {path}')

    presets = INFERENCE_SETTINGS.get('presets', {})
    if preset and preset not in presets:
        raise ValueError(f'unknown preset: {preset}')
    preset_cfg = dict(presets[preset]) if preset else {}

    frame = _imread_unicode(path)
    gray_mean = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
    lighting = 'nighttime' if gray_mean < 85.0 else 'daytime'

    roi_polygon = load_roi(roi if roi is not None else preset_cfg.get('roi_polygon'))
    grid_size = int(INFERENCE_SETTINGS.get('roi', {}).get('grid_size', 100))
    eff_imgsz = imgsz if imgsz is not None else preset_cfg.get('imgsz')
    eff_conf = preset_cfg.get('conf')
    det_engine = detector or VehicleDetector(weights=weights, conf=eff_conf, imgsz=eff_imgsz)
    raw_dets = det_engine.detect(frame)
    roi_dets = filter_detections_in_roi(raw_dets, roi_polygon)

    counts = [sum(d['class_id'] == k for d in roi_dets) for k in range(4)]
    pcu = float(sum(counts[k] * PCU_WEIGHTS[k] for k in range(4)))
    occ = roi_occupancy_ratio(roi_dets, roi_polygon, grid_size=grid_size)
    feat_vec = feature_vector_from_detections(raw_dets, lighting)

    if hybrid_checkpoint:
        ckpt = Path(hybrid_checkpoint)
    else:
        candidates = [
            ROOT / 'outputs/checkpoints/v1_full/hybrid_mlp/default/best_hybrid.pt',
            ROOT / 'outputs/checkpoints/v1_full/hybrid_mlp/feature_v1_20261211/best_hybrid.pt',
        ]
        ckpt = next((p for p in candidates if p.is_file()), candidates[0])
    total_roi_veh = sum(counts)
    if ckpt.is_file():
        level, prob_cong, class_probs = _mlp_classify_image(ckpt, feat_vec)
        engine_name = f"{Path(det_engine.weights).name}+hybrid_mlp"
        score_type = 'uncalibrated_model_score'
        # Guard against small custom ROI with very few vehicles (e.g. 2 buses on open road)
        if roi is not None and total_roi_veh < 5 and pcu < 6.0 and level == 2:
            level = 1 if total_roi_veh >= 3 else 0
            prob_cong = min(prob_cong, 0.35 if level == 1 else 0.15)
    else:
        level, prob_cong, class_probs = _rule_classify_image(pcu, occ, total_vehicles=total_roi_veh)
        engine_name = f"{Path(det_engine.weights).name}+roi_rules"
        score_type = 'rule_score'

    if cnn_checkpoint and Path(cnn_checkpoint).is_file():
        w_hyb = max(0.0, min(1.0, float(ensemble_weight)))
        cnn_prob = _cnn_predict_prob(cnn_checkpoint, frame)
        prob_cong = float(w_hyb * prob_cong + (1.0 - w_hyb) * cnn_prob)
        level = 2 if prob_cong >= 0.5 else (1 if level >= 1 else 0)
        engine_name = f'{engine_name}+cnn_ensemble'
        score_type = 'ensemble_soft_vote'

    out_vis_path = None
    if save_vis:
        out_vis_path = Path(save_vis)
        hud = {
            'congestion_level': level,
            'motorbike_count': counts[0],
            'car_count': counts[1],
            'bus_count': counts[2],
            'truck_count': counts[3],
            'total_vehicles': sum(counts),
            'pcu_score': pcu,
            'roi_occupancy': occ,
            'score_level_2': prob_cong,
        }
        annotated = draw_frame_overlay(frame, roi_dets, roi_polygon, hud)
        _imwrite_unicode(out_vis_path, annotated)

    result = {
        'image': str(path),
        'model_version': engine_name,
        'lighting_condition': lighting,
        'congestion_level': level,
        'congestion_label': LEVEL_META[level][0],
        'is_congested': level == 2,
        'probability': round(prob_cong, 4),
        'score_level_2': round(prob_cong, 4),
        'score_type': score_type,
        'score_calibrated': False,
        'class_probabilities': class_probs,
        'motorbike_count': counts[0],
        'car_count': counts[1],
        'bus_count': counts[2],
        'truck_count': counts[3],
        'total_vehicles': sum(counts),
        'pcu_score': round(pcu, 2),
        'roi_occupancy': round(occ, 4),
        'detections_total': len(raw_dets),
        'detections_in_roi': len(roi_dets),
        'output_image': str(out_vis_path) if out_vis_path else None,
    }

    if save_db:
        try:
            with connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO inference_jobs(input_type, source_path, camera_id, model_version, status, "
                        "summary_json, output_media_path, completed_at) "
                        "VALUES ('image', %s, %s, %s, 'completed', %s, %s, NOW())",
                        (
                            str(path), camera_id, engine_name,
                            json.dumps(result, ensure_ascii=False),
                            str(out_vis_path) if out_vis_path else None,
                        ),
                    )
                    result['job_id'] = cur.lastrowid
                conn.commit()
        except Exception as exc:
            if not db_optional:
                raise
            result['history_error'] = str(exc)
    return result
