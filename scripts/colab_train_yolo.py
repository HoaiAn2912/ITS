"""1-click GPU training & ONNX export script for 4-class Vietnam traffic YOLO11s.

Usage (Google Colab / Kaggle GPU):
    python scripts/colab_train_yolo.py --data /path/to/dataset.yaml --epochs 40 --imgsz 640
"""

import argparse
from pathlib import Path
import shutil
import tempfile

import yaml


def main():
    parser = argparse.ArgumentParser(description='Fine-tune YOLO11s on 4-class ITS dataset and export ONNX')
    parser.add_argument('--data', required=True, help='Path to YOLO dataset.yaml exported by `python -m src.cli export-yolo`')
    parser.add_argument('--weights', default='yolo11s.pt', help='Base pretrained weights (e.g. yolo11s.pt, yolo11m.pt)')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--device', default='0', help='CUDA device index (e.g. 0) or cpu')
    parser.add_argument('--project', default='outputs/yolo_runs')
    parser.add_argument('--name', default='yolo11s_vn_traffic')
    parser.add_argument('--export-dir', default='outputs/weights')
    args = parser.parse_args()

    data_yaml = Path(args.data)
    if not data_yaml.is_file():
        raise FileNotFoundError(f'dataset.yaml not found: {data_yaml}')
    if args.epochs < 1 or args.imgsz < 32 or args.batch < 1:
        raise ValueError('epochs, imgsz and batch must be positive')
    dataset = yaml.safe_load(data_yaml.read_text(encoding='utf-8'))
    if not isinstance(dataset, dict) or not all(k in dataset for k in ('train', 'val', 'names')):
        raise ValueError('dataset.yaml must contain train, val and names')
    names = dataset['names']
    if len(names) != 4:
        raise ValueError('ITS detector requires exactly four vehicle classes')
    # Exports created on Windows carry an absolute Windows path. Rebase the
    # copied dataset to its current location on Colab or Kaggle.
    dataset['path'] = str(data_yaml.resolve().parent)

    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    target_pt = export_dir / f'{args.name}.pt'
    target_onnx = export_dir / f'{args.name}.onnx'
    if target_pt.exists() or target_onnx.exists():
        raise FileExistsError(f'weights already exist for run {args.name}')

    from ultralytics import YOLO

    model = YOLO(args.weights)
    with tempfile.NamedTemporaryFile('w', suffix='.yaml', prefix='its_train_',
                                     dir=export_dir, encoding='utf-8', delete=False) as tmp:
        yaml.safe_dump(dataset, tmp, sort_keys=False)
        train_yaml = Path(tmp.name)
    try:
        results = model.train(
        data=str(train_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=False,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        fliplr=0.5,
        flipud=0.0,  # Traffic cameras are always upright
        )
    finally:
        train_yaml.unlink(missing_ok=True)

    best_pt = Path(results.save_dir) / 'weights' / 'best.pt'
    if not best_pt.is_file():
        raise RuntimeError(f'best.pt not found after training in {results.save_dir}')

    shutil.copy2(best_pt, target_pt)

    best_model = YOLO(str(target_pt))
    onnx_path = Path(best_model.export(format='onnx', imgsz=args.imgsz, opset=12, dynamic=False, simplify=False))
    if onnx_path.resolve() != target_onnx.resolve():
        shutil.copy2(onnx_path, target_onnx)

    print(f'Done! Saved:\n - PyTorch: {target_pt}\n - ONNX CPU: {target_onnx}')


if __name__ == '__main__':
    main()
