"""Extract verified statistics from MySQL & outputs/reports and generate publication-ready charts for the ITS report.

Outputs:
  - docs/report/report_stats.json
  - docs/report/figures/fig1_data_sources.png
  - docs/report/figures/fig2_vehicle_classes.png
  - docs/report/figures/fig3_congestion_distribution.png
  - docs/report/figures/fig4_model_comparison.png
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.db import connect

OUT_DIR = ROOT / 'docs/report'
FIG_DIR = OUT_DIR / 'figures'


def fetch_stats():
    stats = {}
    with connect() as conn:
        with conn.cursor() as cur:
            # 1. Images by source and quality
            cur.execute(
                "SELECT dataset_source, quality_status, COUNT(*) AS cnt, "
                "SUM(is_augmented) AS aug_cnt, SUM(is_representative) AS rep_cnt "
                "FROM images GROUP BY dataset_source, quality_status ORDER BY dataset_source, quality_status"
            )
            stats['images_by_source_quality'] = cur.fetchall()

            cur.execute("SELECT COUNT(*) AS n FROM images")
            stats['total_images'] = cur.fetchone()['n']

            cur.execute("SELECT COUNT(*) AS n FROM cameras")
            stats['total_cameras'] = cur.fetchone()['n']

            # 2. Vehicle annotations by class and lighting
            cur.execute(
                "SELECT vc.class_name, i.lighting_condition, a.source, COUNT(*) AS cnt "
                "FROM vehicle_annotations a "
                "JOIN vehicle_classes vc ON vc.class_id = a.class_id "
                "JOIN images i ON i.image_id = a.image_id "
                "WHERE a.is_valid = 1 "
                "GROUP BY vc.class_name, i.lighting_condition, a.source"
            )
            stats['vehicles_breakdown'] = cur.fetchall()

            cur.execute("SELECT COUNT(*) AS n FROM vehicle_annotations WHERE is_valid = 1")
            stats['total_annotations'] = cur.fetchone()['n']

            # 3. Congestion labels (v1_pcu_area)
            cur.execute(
                "SELECT l.congestion_level, l.congestion_binary, l.label_source, COUNT(*) AS cnt, "
                "ROUND(AVG(l.pcu_score), 2) AS avg_pcu, ROUND(AVG(l.bbox_area_ratio), 4) AS avg_area, "
                "ROUND(AVG(l.total_vehicles), 2) AS avg_veh "
                "FROM congestion_labels l WHERE l.rule_version = 'v1_pcu_area' "
                "GROUP BY l.congestion_level, l.congestion_binary, l.label_source "
                "ORDER BY l.congestion_level"
            )
            stats['congestion_breakdown'] = cur.fetchall()

            cur.execute(
                "SELECT pcu_score, bbox_area_ratio, total_vehicles, congestion_level "
                "FROM congestion_labels WHERE rule_version = 'v1_pcu_area'"
            )
            lbl_rows = cur.fetchall()
            pcus = np.array([r['pcu_score'] for r in lbl_rows], dtype=float)
            areas = np.array([r['bbox_area_ratio'] for r in lbl_rows], dtype=float)
            vehs = np.array([r['total_vehicles'] for r in lbl_rows], dtype=float)
            stats['label_percentiles'] = {
                'count': len(lbl_rows),
                'pcu': {f'p{p}': round(float(np.percentile(pcus, p)), 2) for p in (25, 50, 75, 90, 99)} | {'max': round(float(pcus.max()), 2)},
                'area': {f'p{p}': round(float(np.percentile(areas, p)), 4) for p in (25, 50, 75, 90, 99)} | {'max': round(float(areas.max()), 4)},
                'vehicles': {f'p{p}': round(float(np.percentile(vehs, p)), 1) for p in (25, 50, 75, 90, 99)} | {'max': int(vehs.max())},
            }

            # 4. Splits (v1_full)
            cur.execute(
                "SELECT split_name, COUNT(*) AS cnt FROM dataset_splits "
                "WHERE split_version = 'v1_full' GROUP BY split_name"
            )
            stats['v1_full_splits'] = cur.fetchall()

            # 5. Model experiments
            cur.execute(
                "SELECT experiment_id, experiment_name, backbone, split_version, eval_split, "
                "accuracy, recall_sensitivity, specificity, precision_score, f1_score, roc_auc, created_at "
                "FROM model_experiments ORDER BY experiment_id"
            )
            stats['model_experiments'] = cur.fetchall()

            # 6. Inference jobs
            cur.execute("SELECT input_type, COUNT(*) AS cnt FROM inference_jobs GROUP BY input_type")
            stats['inference_jobs'] = cur.fetchall()

    # Load JSON reports if present
    for key, rel in [
        ('cnn_v1_full', 'outputs/reports/v1_full_test.json'),
        ('hybrid_v1_full', 'outputs/reports/hybrid_mlp_v1_full_test.json'),
    ]:
        p = ROOT / rel
        if p.is_file():
            stats[key] = json.loads(p.read_text(encoding='utf-8'))

    # Count videos installed
    vid_root = ROOT / 'data/videos'
    stats['videos_installed'] = {
        'train': len(list((vid_root / 'train').glob('*.mp4'))) if (vid_root / 'train').exists() else 0,
        'test': len(list((vid_root / 'test').glob('*.mp4'))) if (vid_root / 'test').exists() else 0,
        'drone': len(list(vid_root.glob('*.mp4'))) if vid_root.exists() else 0,
    }
    return stats, pcus, areas, np.array([r['congestion_level'] for r in lbl_rows], dtype=int)


def generate_figures(stats, pcus, areas, levels):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.25})

    # Fig 1: Dataset sources & representative vs augmented
    sources = ['archive_daytime', 'archive_nighttime', 'image_ds']
    labels_x = ['Archive Daytime\n(SoICT 2024)', 'Archive Nighttime\n(SoICT 2024)', 'Real-world DS\n(image/ds)']
    rep_vals, aug_vals, invalid_vals = [], [], []
    for src in sources:
        rows = [r for r in stats['images_by_source_quality'] if r['dataset_source'] == src]
        valid_rep = sum(int(r['rep_cnt'] or 0) for r in rows if r['quality_status'] == 'valid')
        valid_tot = sum(int(r['cnt']) for r in rows if r['quality_status'] == 'valid')
        inv_tot = sum(int(r['cnt']) for r in rows if r['quality_status'] != 'valid')
        rep_vals.append(valid_rep)
        aug_vals.append(max(0, valid_tot - valid_rep))
        invalid_vals.append(inv_tot)

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
    x = np.arange(len(sources))
    ax.bar(x, rep_vals, label='Ảnh gốc đại diện hợp lệ (is_representative=1)', color='#2563eb')
    ax.bar(x, aug_vals, bottom=rep_vals, label='Bản augment .rf. loại trừ khi split', color='#93c5fd')
    ax.bar(x, invalid_vals, bottom=np.array(rep_vals) + np.array(aug_vals), label='Ảnh lọc bỏ (blurry/duplicate)', color='#ef4444')
    for i, (r, a, inv) in enumerate(zip(rep_vals, aug_vals, invalid_vals)):
        tot = r + a + inv
        ax.text(i, tot + 600, f'{tot:,}\n(gốc: {r:,})', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x)
    ax.set_ylabel('Số lượng ảnh')
    ax.set_title('Hình 1: Phân bố dữ liệu ảnh theo nguồn & lọc chống Data Leakage (Tổng 49,609 ảnh)')
    ax.set_ylim(0, max(np.array(rep_vals) + np.array(aug_vals) + np.array(invalid_vals)) * 1.18)
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig1_data_sources.png')
    plt.close(fig)

    # Fig 2: Vehicle class distribution (Day vs Night)
    classes = ['motorbike', 'car', 'bus', 'truck']
    day_cnt = [sum(int(r['cnt']) for r in stats['vehicles_breakdown'] if r['class_name'] == c and r['lighting_condition'] == 'daytime') for c in classes]
    night_cnt = [sum(int(r['cnt']) for r in stats['vehicles_breakdown'] if r['class_name'] == c and r['lighting_condition'] == 'nighttime') for c in classes]

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
    x = np.arange(len(classes))
    w = 0.36
    b1 = ax.bar(x - w / 2, day_cnt, width=w, label='Ban ngày (Daytime)', color='#f59e0b')
    b2 = ax.bar(x + w / 2, night_cnt, width=w, label='Ban đêm (Nighttime)', color='#1e3a8a')
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 2500, f'{int(h):,}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(['Xe máy\n(PCU=0.25)', 'Ô tô con\n(PCU=1.0)', 'Xe buýt\n(PCU=2.0)', 'Xe tải\n(PCU=2.5)'])
    ax.set_ylabel('Số lượng đối tượng (Bounding Boxes)')
    ax.set_title('Hình 2: Phân bố 4 lớp phương tiện chuẩn hóa theo điều kiện ánh sáng')
    ax.set_ylim(0, max(day_cnt + night_cnt) * 1.15)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig2_vehicle_classes.png')
    plt.close(fig)

    # Fig 3: Congestion 3-level & PCU histogram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=160)
    lvl_counts = [int((levels == k).sum()) for k in (0, 1, 2)]
    colors = ['#22c55e', '#f59e0b', '#ef4444']
    ax1.bar(['0: Thông thoáng\n(Free Flow)', '1: Đông đúc\n(Moderate)', '2: Kẹt xe\n(Congested)'], lvl_counts, color=colors)
    for i, v in enumerate(lvl_counts):
        ax1.text(i, v + 500, f'{v:,}\n({v / sum(lvl_counts) * 100:.1f}%)', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax1.set_ylabel('Số lượng ảnh hợp lệ')
    ax1.set_title('Phân bố nhãn 3 mức độ (v1_pcu_area)')
    ax1.set_ylim(0, max(lvl_counts) * 1.2)

    ax2.hist(pcus[levels == 0], bins=30, alpha=0.65, label='Free Flow (0)', color='#22c55e', range=(0, 30))
    ax2.hist(pcus[levels == 1], bins=30, alpha=0.65, label='Moderate (1)', color='#f59e0b', range=(0, 30))
    ax2.hist(pcus[levels == 2], bins=30, alpha=0.65, label='Congested (2)', color='#ef4444', range=(0, 30))
    ax2.set_xlabel('Điểm quy đổi xe con (PCU Score)')
    ax2.set_ylabel('Tần suất ảnh')
    ax2.set_title('Phân bố điểm PCU theo 3 mức độ ùn tắc')
    ax2.legend()
    fig.suptitle('Hình 3: Kết quả gán nhãn Tầng 2 (49,422 ảnh hợp lệ)', fontweight='bold')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig3_congestion_distribution.png')
    plt.close(fig)

    # Fig 4: Model comparison (Baseline CNN MobileNetV3 vs Hybrid Feature MLP)
    cnn = (stats.get('cnn_v1_full') or {}).get('metrics') or {}
    hyb = (stats.get('hybrid_v1_full') or {}).get('test_binary_congested') or {}
    metric_keys = ['accuracy', 'recall_sensitivity', 'specificity', 'precision_score', 'f1_score', 'roc_auc']
    metric_names = ['Accuracy', 'Recall\n(Sensitivity)', 'Specificity', 'Precision', 'F1-Score', 'ROC-AUC']
    cnn_vals = [float(cnn.get(k) or 0.0) for k in metric_keys]
    hyb_vals = [float(hyb.get(k) or 0.0) for k in metric_keys]

    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=160)
    x = np.arange(len(metric_names))
    w = 0.36
    b1 = ax.bar(x - w / 2, cnn_vals, width=w, label='Baseline CNN (MobileNetV3-Small 224×224)', color='#94a3b8')
    b2 = ax.bar(x + w / 2, hyb_vals, width=w, label='Hybrid Engine (Detector Features + MLP)', color='#0ea5e9')
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f'{h:.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel('Giá trị chỉ số (0.0 – 1.0)')
    ax.set_title('Hình 4: So sánh hiệu năng Baseline CNN vs Hybrid Engine trên tập Test v1_full (4,851 ảnh)')
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig4_model_comparison.png')
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats, pcus, areas, levels = fetch_stats()
    generate_figures(stats, pcus, areas, levels)
    out_json = OUT_DIR / 'report_stats.json'
    out_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(f'Saved stats -> {out_json}')
    print(f'Saved figures -> {FIG_DIR}')


if __name__ == '__main__':
    main()
