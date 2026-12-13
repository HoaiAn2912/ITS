"""Download open-source CCTV & highway traffic videos into data/videos/{train,test}.

Sources (100% public, ungated):
  1. Hugging Face: EYEDOL/brb-traffic-videos_RESIZED (128 real CCTV rush-hour clips, 06:00-08:14)
  2. Roboflow Supervision: vehicles.mp4 (multi-lane highway benchmark)
  3. Intel IoT DevKit: car-detection.mp4 (urban CCTV benchmark)
  4. GitHub: highway_mini.mp4 (highway traffic benchmark)
"""

import argparse
from pathlib import Path
import shutil
import urllib.request

import cv2
from huggingface_hub import hf_hub_download

HF_REPO = 'EYEDOL/brb-traffic-videos_RESIZED'

DEFAULT_TRAIN_HF = [
    'normanniles1/normanniles1_2025-10-20-06-00-45.mp4',
    'normanniles1/normanniles1_2025-10-20-06-30-45.mp4',
    'normanniles1/normanniles1_2025-10-20-07-04-45.mp4',
    'normanniles1/normanniles1_2025-10-20-07-30-45.mp4',
    'normanniles1/normanniles1_2025-10-20-07-50-45.mp4',
    'normanniles1/normanniles1_2025-10-20-08-14-45.mp4',
]

DEFAULT_TEST_HF = [
    'normanniles1/normanniles1_2025-10-20-06-15-45.mp4',
    'normanniles1/normanniles1_2025-10-20-07-45-45.mp4',
]

DIRECT_TEST_URLS = [
    ('roboflow_vehicles.mp4', 'https://media.roboflow.com/supervision/video-examples/vehicles.mp4'),
    ('intel_car_detection.mp4', 'https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4'),
    ('highway_mini.mp4', 'https://github.com/AarohiSingla/Speed-detection-of-vehicles/raw/main/highway_mini.mp4'),
]


def probe_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    dur = (frames / fps) if fps > 0 else 0.0
    return dict(width=w, height=h, fps=round(fps, 2), frames=frames, duration_sec=round(dur, 1))


def download_hf_clips(clip_list, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for rel in clip_list:
        dst = out_dir / Path(rel).name
        if not dst.is_file():
            cached = hf_hub_download(repo_id=HF_REPO, filename=rel, repo_type='dataset')
            shutil.copy2(cached, dst)
        size_mb = round(dst.stat().st_size / (1024 * 1024), 2)
        print(f'  [OK] {dst} ({size_mb} MB) -> {probe_video(dst)}', flush=True)


def download_direct_urls(items, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, url in items:
        dst = out_dir / name
        if not dst.is_file():
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=60) as resp, dst.open('wb') as f:
                    shutil.copyfileobj(resp, f)
            except Exception as exc:
                print(f'  [WARN] skipped {name}: {exc}', flush=True)
                continue
        size_mb = round(dst.stat().st_size / (1024 * 1024), 2)
        print(f'  [OK] {dst} ({size_mb} MB) -> {probe_video(dst)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Download open-source CCTV & highway traffic videos')
    parser.add_argument('--root', default='data/videos')
    args = parser.parse_args()

    root = Path(args.root)
    print('=== Downloading TRAIN CCTV clips (EYEDOL/brb-traffic-videos_RESIZED) ===', flush=True)
    download_hf_clips(DEFAULT_TRAIN_HF, root / 'train')

    print('=== Downloading TEST CCTV clips (EYEDOL/brb-traffic-videos_RESIZED) ===', flush=True)
    download_hf_clips(DEFAULT_TEST_HF, root / 'test')

    print('=== Downloading TEST benchmark highway/CCTV clips ===', flush=True)
    download_direct_urls(DIRECT_TEST_URLS, root / 'test')


if __name__ == '__main__':
    main()
