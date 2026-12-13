"""Benchmark VehicleDetector speed (ms/image) and vehicle counts on CPU (PyTorch .pt vs ONNX).

Usage:
    python scripts/benchmark_detector.py --weights yolo11n.pt --export-onnx --samples 20
"""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from src.vision.detector import VehicleDetector


def _sample_images(n=20):
    day = sorted((ROOT / 'data/archive/daytime').glob('*.jpg'))[: n // 2]
    night = sorted((ROOT / 'data/archive/nighttime').glob('*.jpg'))[: n - len(day)]
    return [('daytime', p) for p in day] + [('nighttime', p) for p in night]


def _bench_weights(weights_path, samples, imgsz=640):
    det = VehicleDetector(weights=str(weights_path), imgsz=imgsz)
    # Warmup
    if samples:
        frame0 = cv2.imread(str(samples[0][1]))
        det.detect(frame0)

    times_ms = []
    counts_by_light = {'daytime': 0, 'nighttime': 0}
    moto_by_light = {'daytime': 0, 'nighttime': 0}

    for light, path in samples:
        frame = cv2.imread(str(path))
        t0 = time.perf_counter()
        boxes = det.detect(frame)
        dt = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt)
        counts_by_light[light] += len(boxes)
        moto_by_light[light] += sum(1 for b in boxes if b['class_id'] == 0)

    arr = np.asarray(times_ms, dtype=float)
    return {
        'weights': str(weights_path),
        'imgsz': imgsz,
        'samples': len(samples),
        'mean_ms': round(float(arr.mean()), 1),
        'p50_ms': round(float(np.percentile(arr, 50)), 1),
        'p95_ms': round(float(np.percentile(arr, 95)), 1),
        'fps_est': round(1000.0 / max(float(arr.mean()), 1e-3), 2),
        'detections_daytime': counts_by_light['daytime'],
        'detections_nighttime': counts_by_light['nighttime'],
        'motorbikes_nighttime': moto_by_light['nighttime'],
    }


def main():
    parser = argparse.ArgumentParser(description='Benchmark YOLO detector on CPU local')
    parser.add_argument('--weights', nargs='+', default=['yolo11n.pt'])
    parser.add_argument('--export-onnx', action='store_true', help='Also export first .pt weight to ONNX and benchmark it')
    parser.add_argument('--samples', type=int, default=20)
    parser.add_argument('--imgsz', type=int, default=640)
    args = parser.parse_args()

    weight_list = list(args.weights)
    if args.export_onnx and weight_list and str(weight_list[0]).endswith('.pt'):
        from ultralytics import YOLO
        base_pt = Path(weight_list[0])
        if not base_pt.is_absolute():
            base_pt = ROOT / base_pt
        onnx_dst = base_pt.with_suffix('.onnx')
        if not onnx_dst.is_file():
            YOLO(str(base_pt)).export(format='onnx', imgsz=args.imgsz, opset=12, dynamic=False, simplify=False)
        if onnx_dst.is_file() and str(onnx_dst) not in weight_list:
            weight_list.append(str(onnx_dst))

    samples = _sample_images(args.samples)
    rows = [_bench_weights(w, samples, imgsz=args.imgsz) for w in weight_list]

    out_dir = ROOT / 'outputs/reports'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'detector_benchmark.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')

    md = [
        '# Detector CPU Benchmark',
        '',
        '| Weights | imgsz | Mean (ms) | p50 (ms) | FPS | Detections Day | Detections Night | Motorbikes Night |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for r in rows:
        md.append(
            f"| `{Path(r['weights']).name}` | {r['imgsz']} | {r['mean_ms']} | {r['p50_ms']} | {r['fps_est']} | "
            f"{r['detections_daytime']} | {r['detections_nighttime']} | {r['motorbikes_nighttime']} |"
        )
    (out_dir / 'detector_benchmark.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
