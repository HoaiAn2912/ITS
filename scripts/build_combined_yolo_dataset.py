"""Build a combined 4-class YOLO dataset merging CCTV (SoICT 2024 from MySQL) + Drone (UIT-ADrone).

Usage:
    python scripts/build_combined_yolo_dataset.py --split-version v1_full --cctv-limit 4000 --output data/processed/yolo_combined
"""

import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml

from src.data.export_yolo import export_yolo_dataset
from src.vision.detector import CLASS_NAMES


def _copy_or_link(src, dst, copy_files=False):
    if copy_files:
        shutil.copy2(src, dst)
    else:
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(description='Merge CCTV (MySQL) and UIT-ADrone into one 4-class YOLO dataset')
    parser.add_argument('--split-version', default='v1_full')
    parser.add_argument('--cctv-limit', type=int, default=None, help='Optional limit per split for CCTV export')
    parser.add_argument('--drone-dir', default='data/processed/yolo_drone')
    parser.add_argument('--output', default='data/processed/yolo_combined')
    parser.add_argument('--copy-images', action='store_true')
    args = parser.parse_args()

    out_root = Path(args.output)
    if not out_root.is_absolute():
        out_root = ROOT / out_root

    # 1. Export CCTV base splits
    res = export_yolo_dataset(
        args.split_version,
        output_dir=out_root,
        limit_per_split=args.cctv_limit,
        copy_images=args.copy_images,
    )

    # 2. Merge UIT-ADrone images (85% train / 15% val deterministic split)
    drone_root = Path(args.drone_dir)
    if not drone_root.is_absolute():
        drone_root = ROOT / drone_root
    drone_imgs = sorted((drone_root / 'images/train').glob('*')) if (drone_root / 'images/train').exists() else []
    drone_lbl_dir = drone_root / 'labels/train'

    drone_train = 0
    drone_val = 0
    for idx, img_path in enumerate(drone_imgs):
        lbl_path = drone_lbl_dir / f'{img_path.stem}.txt'
        if not lbl_path.is_file():
            continue
        split = 'val' if (idx % 7 == 0) else 'train'
        _copy_or_link(img_path, out_root / 'images' / split / img_path.name, args.copy_images)
        shutil.copy2(lbl_path, out_root / 'labels' / split / lbl_path.name)
        if split == 'val':
            drone_val += 1
        else:
            drone_train += 1

    yaml_path = out_root / 'dataset.yaml'
    yaml_path.write_text(
        yaml.safe_dump(
            {
                'path': str(out_root.resolve()),
                'train': 'images/train',
                'val': 'images/val',
                'test': 'images/test',
                'names': dict(CLASS_NAMES),
            },
            sort_keys=False,
        ),
        encoding='utf-8',
    )
    print({
        'dataset_yaml': str(yaml_path),
        'cctv_counts': res['counts'],
        'drone_added': {'train': drone_train, 'val': drone_val},
    })


if __name__ == '__main__':
    main()
