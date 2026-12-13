from collections import defaultdict
from pathlib import Path
import shutil
import tempfile

import yaml

from ..config import ROOT, safe_version
from ..db import connect
from ..vision.detector import CLASS_NAMES


def export_yolo_dataset(split_version, output_dir=None, limit_per_split=None, copy_images=False):
    """Export normalized 4-class ITS dataset from MySQL into Ultralytics YOLO format."""
    safe_version(split_version)
    out_root = Path(output_dir) if output_dir else ROOT / 'data/processed/yolo_datasets' / split_version
    if out_root.exists():
        raise ValueError(f'output directory already exists: {out_root}')
    if limit_per_split is not None and int(limit_per_split) <= 0:
        raise ValueError('limit_per_split must be positive')

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT s.split_name, i.image_id, i.file_path "
                "FROM dataset_splits s JOIN images i ON i.image_id = s.image_id "
                "WHERE s.split_version = %s AND s.split_name IN ('train','val','test') "
                "ORDER BY s.split_name, i.image_id",
                (split_version,),
            )
            rows = cur.fetchall()
            if not rows:
                raise ValueError(f'no split rows found for {split_version}')

            by_split = defaultdict(list)
            for r in rows:
                by_split[r['split_name']].append(r)

            selected = []
            for split_name in ('train', 'val', 'test'):
                items = by_split[split_name]
                if limit_per_split is not None:
                    items = items[: int(limit_per_split)]
                by_split[split_name] = items
                selected.extend(items)

            image_ids = [r['image_id'] for r in selected]
            ann_map = defaultdict(list)
            chunk = 2000
            for start in range(0, len(image_ids), chunk):
                batch = image_ids[start : start + chunk]
                placeholders = ','.join(['%s'] * len(batch))
                cur.execute(
                    f"SELECT image_id, class_id, x_center, y_center, width, height "
                    f"FROM vehicle_annotations WHERE is_valid = 1 AND image_id IN ({placeholders})",
                    batch,
                )
                for a in cur.fetchall():
                    ann_map[a['image_id']].append(a)

    source_paths = {}
    for item in selected:
        src_img = (ROOT / item['file_path']).resolve()
        if not src_img.is_relative_to(ROOT.resolve()) or not src_img.is_file():
            raise FileNotFoundError(f'missing or unsafe image for image_id={item["image_id"]}: {item["file_path"]}')
        source_paths[item['image_id']] = src_img

    out_root.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix=f'.{out_root.name}.tmp-', dir=out_root.parent))
    counts = {}
    try:
        for split_name in ('train', 'val', 'test'):
            img_dir = tmp_root / 'images' / split_name
            lbl_dir = tmp_root / 'labels' / split_name
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            counts[split_name] = 0
            for item in by_split[split_name]:
                src_img = source_paths[item['image_id']]
                stem = f"{item['image_id']}_{src_img.stem}"
                dst_img = img_dir / f"{stem}{src_img.suffix.lower()}"
                if copy_images:
                    shutil.copy2(src_img, dst_img)
                else:
                    try:
                        dst_img.hardlink_to(src_img)
                    except OSError:
                        shutil.copy2(src_img, dst_img)
                lines = [
                    f"{a['class_id']} {a['x_center']:.6f} {a['y_center']:.6f} {a['width']:.6f} {a['height']:.6f}"
                    for a in ann_map[item['image_id']]
                ]
                (lbl_dir / f'{stem}.txt').write_text('\n'.join(lines), encoding='utf-8')
                counts[split_name] += 1

        dataset_yaml = {
            'path': str(out_root.resolve()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'names': {k: v for k, v in CLASS_NAMES.items()},
        }
        (tmp_root / 'dataset.yaml').write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding='utf-8')
        if out_root.exists():
            raise FileExistsError(f'output directory already exists: {out_root}')
        tmp_root.rename(out_root)
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
    return {'dataset_yaml': str(out_root / 'dataset.yaml'), 'counts': counts}
