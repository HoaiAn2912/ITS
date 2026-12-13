"""Convert UIT-ADrone MS COCO JSON annotations into 4-class ITS YOLO format.

Maps UIT-ADrone / COCO vehicle categories to the 4 canonical ITS classes:
  0: motorbike (motorcycle, motorbike, motor, bicycle, bike)
  1: car (car, van, taxi)
  2: bus (bus, coach)
  3: truck (truck, tricycle, lorry, container)
"""

from collections import defaultdict
import json
from pathlib import Path
import shutil

import yaml

from ..vision.detector import CLASS_NAMES

NAME_TO_ITS = {
    'motorcycle': 0,
    'motorbike': 0,
    'motor': 0,
    'moto': 0,
    'bicycle': 0,
    'bike': 0,
    'car': 1,
    'van': 1,
    'taxi': 1,
    'bus': 2,
    'coach': 2,
    'truck': 3,
    'lorry': 3,
    'container': 3,
}


def convert_coco_to_yolo(coco_json_path, frames_root, output_dir, split_name='train', limit=None):
    coco_path = Path(coco_json_path)
    if not coco_path.is_file():
        raise FileNotFoundError(f'COCO json not found: {coco_path}')
    frames_dir = Path(frames_root)
    out_root = Path(output_dir)
    img_out = out_root / 'images' / split_name
    lbl_out = out_root / 'labels' / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    data = json.loads(coco_path.read_text(encoding='utf-8'))
    cat_map = {}
    for cat in data.get('categories', []):
        cname = str(cat.get('name', '')).strip().lower()
        if cname in NAME_TO_ITS:
            cat_map[int(cat['id'])] = NAME_TO_ITS[cname]

    anns_by_img = defaultdict(list)
    for ann in data.get('annotations', []):
        its_cls = cat_map.get(int(ann['category_id']))
        if its_cls is None:
            continue
        anns_by_img[int(ann['image_id'])].append((its_cls, ann['bbox']))

    images = data.get('images', [])
    if limit is not None:
        images = images[: int(limit)]

    # Build fallback index by (video_folder/frame_name) to handle nested Google Drive ZIP extracts
    tail2_index = {}
    for p in frames_dir.rglob('*'):
        if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            parts = p.relative_to(frames_dir).parts
            if len(parts) >= 2:
                tail2_index[f'{parts[-2]}/{parts[-1]}'] = p

    exported = 0
    boxes_exported = 0
    for img in images:
        w = float(img.get('width') or 0)
        h = float(img.get('height') or 0)
        if w <= 0 or h <= 0:
            continue
        rel = str(img['file_name']).lstrip('/\\')
        src_img = frames_dir / rel
        if not src_img.is_file():
            rel_parts = Path(rel).parts
            key = f'{rel_parts[-2]}/{rel_parts[-1]}' if len(rel_parts) >= 2 else Path(rel).name
            src_img = tail2_index.get(key)
        if src_img is None or not src_img.is_file():
            continue
        stem = f"drone_{img['id']}_{src_img.stem}"
        dst_img = img_out / f"{stem}{src_img.suffix.lower()}"
        try:
            dst_img.hardlink_to(src_img)
        except OSError:
            shutil.copy2(src_img, dst_img)

        lines = []
        for its_cls, bbox in anns_by_img[int(img['id'])]:
            bx, by, bw, bh = (float(v) for v in bbox)
            if bw <= 0 or bh <= 0:
                continue
            xc = max(0.0, min(1.0, (bx + bw / 2.0) / w))
            yc = max(0.0, min(1.0, (by + bh / 2.0) / h))
            nw = max(0.0, min(1.0, bw / w))
            nh = max(0.0, min(1.0, bh / h))
            lines.append(f'{its_cls} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}')
            boxes_exported += 1
        (lbl_out / f'{stem}.txt').write_text('\n'.join(lines), encoding='utf-8')
        exported += 1

    yaml_path = out_root / 'dataset.yaml'
    if not yaml_path.exists():
        yaml_path.write_text(
            yaml.safe_dump(
                {
                    'path': str(out_root.resolve()),
                    'train': 'images/train',
                    'val': 'images/val',
                    'names': dict(CLASS_NAMES),
                },
                sort_keys=False,
            ),
            encoding='utf-8',
        )
    return {
        'dataset_yaml': str(yaml_path),
        'split': split_name,
        'images_exported': exported,
        'boxes_exported': boxes_exported,
        'mapped_categories': cat_map,
    }
