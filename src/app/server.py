import json
import math
import mimetypes
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2

from ..config import ROOT, safe_version
from ..db import connect
from ..models.hybrid_image import analyze_image, train_hybrid_classifier
from ..models.train import train as train_cnn
from ..video.pipeline import analyze_video
from ..vision.roi import get_active_roi, save_camera_roi, validate_polygon

STATIC = Path(__file__).parent / 'static'
RUN_DIR = ROOT / 'outputs/app_runs'
REPORT_DIR = ROOT / 'docs/report'
REPORT_FIG_DIR = REPORT_DIR / 'figures'
ALLOWED_IMG = {'.jpg', '.jpeg', '.png'}
ALLOWED_VID = {'.mp4', '.avi', '.mkv', '.mov'}
MAX_UPLOAD_BYTES = 250 * 1024 * 1024  # 250 MB

JOBS = {}
JOBS_LOCK = threading.Lock()
TRAIN_JOBS = {}
TRAIN_LOCK = threading.Lock()


def _safe_filename(name, allowed_exts, fallback_ext):
    clean = re.sub(r'[^A-Za-z0-9._-]', '_', Path(name or f'upload{fallback_ext}').name)
    ext = Path(clean).suffix.lower()
    if ext not in allowed_exts:
        ext = fallback_ext
    stem = Path(clean).stem[:40] or 'upload'
    return f'{uuid.uuid4().hex[:10]}_{stem}{ext}'


def _parse_roi_param(raw):
    if not raw or not str(raw).strip():
        return None
    parsed = json.loads(str(raw))
    if isinstance(parsed, dict) and 'polygon' in parsed:
        parsed = parsed['polygon']
    return validate_polygon(parsed)


def _parse_finite_float(raw, name, min_val=None, strictly_positive=False):
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f'{name} must be finite')
    if strictly_positive and val <= 0:
        raise ValueError(f'{name} must be positive')
    if min_val is not None and val < min_val:
        raise ValueError(f'{name} must be >= {min_val}')
    return val


def _query_history(limit=30):
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT j.job_id, j.input_type, j.source_path, j.model_version, j.status, "
                "j.summary_json, j.output_media_path, j.created_at, "
                "(SELECT COUNT(*) FROM video_congestion_events e WHERE e.job_id = j.job_id) AS event_count "
                "FROM inference_jobs j ORDER BY j.job_id DESC LIMIT %s",
                (int(limit),),
            )
            rows = cur.fetchall()
    items = []
    for r in rows:
        summary = r['summary_json']
        if isinstance(summary, str):
            try:
                summary = json.loads(summary)
            except Exception:
                summary = {}
        out_path = r.get('output_media_path')
        out_url = None
        if out_path and Path(out_path).parent.resolve() == RUN_DIR.resolve():
            out_url = f'/outputs/{Path(out_path).name}'
        items.append({
            'job_id': r['job_id'],
            'input_type': r['input_type'],
            'source_path': Path(r['source_path']).name if r['source_path'] else '',
            'model_version': r['model_version'],
            'status': r['status'],
            'event_count': r['event_count'],
            'created_at': str(r['created_at']),
            'summary': summary,
            'output_url': out_url,
        })
    return items


def _query_cameras():
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT c.camera_id, c.camera_code, c.dataset_source, r.polygon_json "
                "FROM cameras c LEFT JOIN camera_rois r ON r.camera_id = c.camera_id AND r.is_active = 1 "
                "ORDER BY c.camera_id LIMIT 50"
            )
            rows = cur.fetchall()
    result = []
    for r in rows:
        poly = r.get('polygon_json')
        if isinstance(poly, str):
            poly = json.loads(poly)
        result.append({
            'camera_id': r['camera_id'],
            'camera_code': r['camera_code'],
            'dataset_source': r['dataset_source'],
            'polygon': poly,
        })
    return result


def _run_video_job(job_id, in_path, out_path, weights, roi, fps, confirm_sec, preset, save_db=True):
    try:
        def on_progress(p):
            with JOBS_LOCK:
                if job_id in JOBS:
                    JOBS[job_id]['progress'] = round(float(p) * 100.0, 1)

        try:
            res = analyze_video(
                in_path,
                weights=weights,
                roi=roi,
                target_fps=fps,
                save_vis=out_path,
                confirm_sec=confirm_sec,
                preset=preset,
                save_db=save_db,
                progress_cb=on_progress,
            )
        except Exception:
            if not save_db:
                raise
            res = analyze_video(
                in_path,
                weights=weights,
                roi=roi,
                target_fps=fps,
                save_vis=out_path,
                confirm_sec=confirm_sec,
                preset=preset,
                save_db=False,
                progress_cb=on_progress,
            )
        res['output_url'] = f'/outputs/{out_path.name}'
        with JOBS_LOCK:
            JOBS[job_id].update({'status': 'completed', 'progress': 100.0, 'result': res})
    except Exception as exc:
        with JOBS_LOCK:
            JOBS[job_id].update({'status': 'failed', 'error': str(exc)})


def _query_report_data():
    stats_path = REPORT_DIR / 'report_stats.json'
    stats = json.loads(stats_path.read_text(encoding='utf-8')) if stats_path.is_file() else {}
    # Refresh live model_experiments & table counts directly from MySQL
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT COUNT(*) AS n FROM images')
            stats['total_images'] = cur.fetchone()['n']
            cur.execute('SELECT COUNT(*) AS n FROM vehicle_annotations WHERE is_valid=1')
            stats['total_annotations'] = cur.fetchone()['n']
            cur.execute('SELECT COUNT(*) AS n FROM videos')
            stats['total_videos'] = cur.fetchone()['n']
            cur.execute('SELECT COUNT(*) AS n FROM inference_jobs')
            stats['total_jobs'] = cur.fetchone()['n']
            cur.execute(
                "SELECT experiment_id, experiment_name, backbone, split_version, eval_split, "
                "accuracy, recall_sensitivity, specificity, precision_score, f1_score, roc_auc, created_at "
                "FROM model_experiments ORDER BY experiment_id DESC LIMIT 20"
            )
            stats['model_experiments'] = cur.fetchall()

    figures = []
    if REPORT_FIG_DIR.is_dir():
        for p in sorted(REPORT_FIG_DIR.glob('*.png')):
            figures.append({'name': p.name, 'url': f'/report-figures/{p.name}'})
    files = []
    for fname in ('BAO_CAO_TONG_HOP_ITS.docx', 'BAO_CAO_TONG_HOP_ITS.md', 'report_stats.json'):
        if (REPORT_DIR / fname).is_file():
            files.append({'name': fname, 'url': f'/report-files/{fname}'})
    stats['figures'] = figures
    stats['report_files'] = files
    return stats


def _run_train_job(job_id, params):
    model_type = params['model_type']
    total_epochs = int(params['epochs'])

    def on_epoch(ep, tot, message):
        pct = round(min(99.0, (ep / max(1, tot)) * 100.0), 1)
        with TRAIN_LOCK:
            job = TRAIN_JOBS.get(job_id)
            if job is not None:
                job['current_epoch'] = int(ep)
                job['total_epochs'] = int(tot)
                job['progress'] = pct
                job['logs'] = (job['logs'] + [str(message)])[-40:]

    try:
        if model_type == 'hybrid_mlp':
            res = train_hybrid_classifier(
                split_version=params['split_version'],
                rule_version=params.get('rule_version', 'v1_pcu_area'),
                epochs=total_epochs,
                seed=int(params.get('seed', 42)),
                run_name=params['run_name'],
                progress_cb=on_epoch,
            )
            with TRAIN_LOCK:
                TRAIN_JOBS[job_id].update({
                    'status': 'completed',
                    'progress': 100.0,
                    'current_epoch': total_epochs,
                    'result': res,
                    'finished_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                })
        elif model_type == 'cnn':
            ckpt = train_cnn(
                split_version=params['split_version'],
                backbone=params.get('backbone', 'mobilenet_v3_small'),
                epochs=total_epochs,
                batch_size=int(params.get('batch_size', 16)),
                max_train_samples=params.get('max_train_samples'),
                freeze_backbone=bool(params.get('freeze_backbone', True)),
                run_name=params['run_name'],
                seed=int(params.get('seed', 42)),
                img_size=int(params.get('img_size', 224)),
                progress_cb=on_epoch,
            )
            with TRAIN_LOCK:
                TRAIN_JOBS[job_id].update({
                    'status': 'completed',
                    'progress': 100.0,
                    'current_epoch': total_epochs,
                    'result': {'checkpoint': str(ckpt)},
                    'finished_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                })
        elif model_type == 'yolo_local':
            data_yaml = ROOT / 'data/processed/yolo_vn_fast/dataset.yaml'
            if not data_yaml.is_file():
                raise FileNotFoundError(f'YOLO dataset not found: {data_yaml}')
            cmd = [
                sys.executable,
                str(ROOT / 'scripts/colab_train_yolo.py'),
                '--data', str(data_yaml),
                '--weights', 'yolo11n.pt',
                '--epochs', str(total_epochs),
                '--imgsz', str(int(params.get('img_size', 416))),
                '--batch', '8',
                '--device', 'cpu',
                '--name', params['run_name'],
                '--export-dir', str(ROOT / 'outputs/weights'),
            ]
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
            )
            ep_re = re.compile(r'^\s*(\d+)/(\d+)\s+\S+.*?(\d+)%')
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                m = ep_re.search(line)
                if m:
                    cur_ep, tot_ep, ep_pct = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    overall = round(min(99.0, ((cur_ep - 1) + ep_pct / 100.0) / max(1, tot_ep) * 100.0), 1)
                    with TRAIN_LOCK:
                        job = TRAIN_JOBS.get(job_id)
                        if job is not None:
                            job['current_epoch'] = cur_ep
                            job['total_epochs'] = tot_ep
                            job['progress'] = overall
                            job['logs'] = (job['logs'] + [f'Epoch {cur_ep}/{tot_ep} ({ep_pct}%)'])[-40:]
                elif any(k in line for k in ('mAP50', 'Done!', 'Saved:', 'ONNX: export success')):
                    with TRAIN_LOCK:
                        job = TRAIN_JOBS.get(job_id)
                        if job is not None:
                            job['logs'] = (job['logs'] + [line])[-40:]
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f'YOLO training exited with code {rc}')
            with TRAIN_LOCK:
                TRAIN_JOBS[job_id].update({
                    'status': 'completed',
                    'progress': 100.0,
                    'current_epoch': total_epochs,
                    'result': {
                        'checkpoint': str(ROOT / 'outputs/weights' / f"{params['run_name']}.pt"),
                        'onnx': str(ROOT / 'outputs/weights' / f"{params['run_name']}.onnx"),
                    },
                    'finished_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                })
        else:
            raise ValueError(f'unsupported model_type: {model_type}')
    except Exception as exc:
        with TRAIN_LOCK:
            TRAIN_JOBS[job_id].update({
                'status': 'failed',
                'error': str(exc),
                'finished_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            })


def make_handler(default_weights=None, hybrid_checkpoint=None):
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, payload, status=200):
            body = json.dumps(payload, ensure_ascii=False, default=str).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path):
            if not path.is_file():
                self._send_json({'error': 'not found'}, 404)
                return
            mime, _ = mimetypes.guess_type(str(path))
            data = path.read_bytes()
            total = len(data)
            range_header = self.headers.get('Range')
            if range_header and range_header.startswith('bytes='):
                spec = range_header[len('bytes='):].split(',')[0].strip()
                parts = spec.split('-', 1)
                start = int(parts[0]) if parts[0] else 0
                end = int(parts[1]) if len(parts) > 1 and parts[1] else total - 1
                start = max(0, min(start, total - 1))
                end = max(start, min(end, total - 1))
                chunk = data[start : end + 1]
                self.send_response(206)
                self.send_header('Content-Type', mime or 'application/octet-stream')
                self.send_header('Accept-Ranges', 'bytes')
                self.send_header('Content-Range', f'bytes {start}-{end}/{total}')
                self.send_header('Content-Length', str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime or 'application/octet-stream')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(total))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed = urlsplit(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ('/', '/index.html'):
                self._send_file(STATIC / 'index.html')
                return
            if parsed.path.startswith('/outputs/'):
                raw_rel = parsed.path[len('/outputs/'):]
                if '/' in raw_rel or '\\' in raw_rel or raw_rel in ('', '.', '..'):
                    self._send_json({'error': 'not found'}, 404)
                    return
                self._send_file(RUN_DIR / raw_rel)
                return
            if parsed.path.startswith('/report-figures/'):
                raw_rel = parsed.path[len('/report-figures/'):]
                if '/' in raw_rel or '\\' in raw_rel or raw_rel in ('', '.', '..'):
                    self._send_json({'error': 'not found'}, 404)
                    return
                self._send_file(REPORT_FIG_DIR / raw_rel)
                return
            if parsed.path.startswith('/report-files/'):
                raw_rel = parsed.path[len('/report-files/'):]
                if '/' in raw_rel or '\\' in raw_rel or raw_rel in ('', '.', '..'):
                    self._send_json({'error': 'not found'}, 404)
                    return
                self._send_file(REPORT_DIR / raw_rel)
                return
            if parsed.path == '/api/report/data':
                try:
                    self._send_json(_query_report_data())
                except Exception as exc:
                    self._send_json({'error': f'report unavailable: {exc}'}, 503)
                return
            if parsed.path == '/api/train/jobs':
                with TRAIN_LOCK:
                    items = list(reversed(list(TRAIN_JOBS.values())))
                self._send_json({'jobs': items})
                return
            if parsed.path.startswith('/api/train/'):
                tid = parsed.path[len('/api/train/'):]
                with TRAIN_LOCK:
                    job = TRAIN_JOBS.get(tid)
                if not job:
                    self._send_json({'error': 'train job not found'}, 404)
                    return
                self._send_json(job)
                return
            if parsed.path == '/api/history':
                limit = max(1, min(100, int(qs.get('limit', ['30'])[0])))
                try:
                    self._send_json({'items': _query_history(limit)})
                except Exception as exc:
                    self._send_json({'error': f'history unavailable: {exc}'}, 503)
                return
            if parsed.path == '/api/cameras':
                try:
                    self._send_json({'cameras': _query_cameras()})
                except Exception as exc:
                    self._send_json({'error': f'cameras unavailable: {exc}'}, 503)
                return
            if parsed.path.startswith('/api/jobs/'):
                job_id = parsed.path[len('/api/jobs/'):]
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                if not job:
                    self._send_json({'error': 'job not found'}, 404)
                    return
                self._send_json(job)
                return
            self._send_json({'error': 'not found'}, 404)

        def do_POST(self):
            parsed = urlsplit(self.path)
            qs = parse_qs(parsed.query)
            length = int(self.headers.get('Content-Length', '0'))
            if parsed.path != '/api/report/refresh' and (length <= 0 or length > MAX_UPLOAD_BYTES):
                self._send_json({'error': 'invalid upload size'}, 400)
                return
            raw_body = self.rfile.read(length) if length > 0 else b''

            # Refresh report stats, figures & Word docx
            if parsed.path == '/api/report/refresh':
                try:
                    subprocess.run([sys.executable, str(ROOT / 'scripts/generate_report_assets.py')], check=True)
                    subprocess.run([sys.executable, str(ROOT / 'scripts/export_report_docx.py')], check=True)
                    self._send_json({'ok': True, 'data': _query_report_data()}, 200)
                except Exception as exc:
                    self._send_json({'error': f'refresh failed: {exc}'}, 500)
                return

            # Start background retraining job: POST /api/train
            if parsed.path == '/api/train':
                try:
                    body = json.loads(raw_body.decode('utf-8'))
                    model_type = str(body.get('model_type', 'hybrid_mlp'))
                    if model_type not in {'hybrid_mlp', 'cnn', 'yolo_local'}:
                        raise ValueError('model_type must be hybrid_mlp, cnn, or yolo_local')
                    epochs = int(body.get('epochs', 20 if model_type == 'hybrid_mlp' else 2))
                    if not (1 <= epochs <= 100):
                        raise ValueError('epochs must be between 1 and 100')
                    split_version = safe_version(str(body.get('split_version', 'v1_full')))
                    run_name = safe_version(str(body.get('run_name') or f'web_{uuid.uuid4().hex[:6]}'))
                    max_samples = body.get('max_train_samples')
                    if max_samples is not None and str(max_samples).strip() != '':
                        max_samples = int(max_samples)
                        if max_samples <= 0:
                            raise ValueError('max_train_samples must be positive')
                    else:
                        max_samples = None
                    params = {
                        'model_type': model_type,
                        'split_version': split_version,
                        'run_name': run_name,
                        'epochs': epochs,
                        'seed': int(body.get('seed', 42)),
                        'backbone': str(body.get('backbone', 'mobilenet_v3_small')),
                        'batch_size': int(body.get('batch_size', 16)),
                        'img_size': int(body.get('img_size', 416 if model_type == 'yolo_local' else 224)),
                        'max_train_samples': max_samples,
                        'freeze_backbone': bool(body.get('freeze_backbone', True)),
                    }
                except Exception as exc:
                    self._send_json({'error': f'invalid train config: {exc}'}, 400)
                    return

                job_id = uuid.uuid4().hex[:12]
                with TRAIN_LOCK:
                    TRAIN_JOBS[job_id] = {
                        'job_id': job_id,
                        'model_type': params['model_type'],
                        'run_name': params['run_name'],
                        'split_version': params['split_version'],
                        'status': 'running',
                        'progress': 0.0,
                        'current_epoch': 0,
                        'total_epochs': params['epochs'],
                        'logs': [f"Khởi động train {params['model_type']} ({params['run_name']}, {params['epochs']} epochs)..."],
                        'started_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                        'result': None,
                        'error': None,
                    }
                worker = threading.Thread(target=_run_train_job, args=(job_id, params), daemon=True)
                worker.start()
                self._send_json({'job_id': job_id, 'status': 'running', 'progress': 0.0}, 202)
                return

            # Save camera ROI: POST /api/cameras/<id>/roi
            m_cam = re.fullmatch(r'/api/cameras/(\d+)/roi', parsed.path)
            if m_cam:
                try:
                    body = json.loads(raw_body.decode('utf-8'))
                    saved = save_camera_roi(
                        int(m_cam.group(1)),
                        body['polygon'],
                        roi_name=body.get('roi_name', 'web_roi'),
                    )
                    self._send_json(saved, 200)
                except Exception as exc:
                    self._send_json({'error': str(exc)}, 400)
                return

            orig_name = self.headers.get('X-Filename', 'upload')

            # Extract first frame preview for browser ROI drawing
            if parsed.path == '/api/preview/video':
                fname = _safe_filename(orig_name, ALLOWED_VID, '.mp4')
                in_path = RUN_DIR / f'tmp_{fname}'
                prev_path = RUN_DIR / f'preview_{Path(fname).stem}.jpg'
                in_path.write_bytes(raw_body)
                cap = cv2.VideoCapture(str(in_path))
                try:
                    ok, frame = cap.read()
                finally:
                    cap.release()
                    in_path.unlink(missing_ok=True)
                if not ok or frame is None:
                    self._send_json({'error': 'failed to decode video frame'}, 400)
                    return
                ok_enc, buf = cv2.imencode('.jpg', frame)
                if not ok_enc:
                    self._send_json({'error': 'failed to encode preview'}, 500)
                    return
                prev_path.write_bytes(buf.tobytes())
                self._send_json({'preview_url': f'/outputs/{prev_path.name}'}, 200)
                return

            preset = qs.get('preset', [None])[0] or None
            try:
                roi = _parse_roi_param(qs.get('roi', [None])[0])
            except Exception as exc:
                self._send_json({'error': f'invalid roi: {exc}'}, 400)
                return

            if parsed.path == '/api/analyze/image':
                fname = _safe_filename(orig_name, ALLOWED_IMG, '.jpg')
                in_path = RUN_DIR / f'in_{fname}'
                out_path = RUN_DIR / f'vis_{Path(fname).stem}.jpg'
                in_path.write_bytes(raw_body)
                try:
                    kwargs = dict(weights=default_weights, roi=roi, save_vis=out_path, save_db=True, db_optional=True)
                    if hybrid_checkpoint:
                        kwargs['hybrid_checkpoint'] = hybrid_checkpoint
                    if preset:
                        kwargs['preset'] = preset
                    res = analyze_image(in_path, **kwargs)
                    res['output_url'] = f'/outputs/{out_path.name}'
                    self._send_json(res, 200)
                except Exception as exc:
                    self._send_json({'error': str(exc)}, 500)
                return

            if parsed.path == '/api/analyze/video':
                try:
                    fps = _parse_finite_float(qs.get('fps', ['5'])[0], 'fps', strictly_positive=True)
                    confirm_sec = _parse_finite_float(qs.get('confirm_sec', ['15'])[0], 'confirm_sec', min_val=0.0)
                except Exception as exc:
                    self._send_json({'error': str(exc)}, 400)
                    return
                fname = _safe_filename(orig_name, ALLOWED_VID, '.mp4')
                in_path = RUN_DIR / f'in_{fname}'
                out_path = RUN_DIR / f'vis_{Path(fname).stem}.mp4'
                in_path.write_bytes(raw_body)
                job_id = uuid.uuid4().hex[:12]
                with JOBS_LOCK:
                    JOBS[job_id] = {'job_id': job_id, 'status': 'running', 'progress': 0.0}
                worker = threading.Thread(
                    target=_run_video_job,
                    args=(job_id, in_path, out_path, default_weights, roi, fps, confirm_sec, preset, True),
                    daemon=True,
                )
                worker.start()
                self._send_json({'job_id': job_id, 'status': 'running'}, 202)
                return

            self._send_json({'error': 'not found'}, 404)

    return Handler


def serve_app(port=8780, weights=None, hybrid_checkpoint=None):
    server = ThreadingHTTPServer(('127.0.0.1', int(port)), make_handler(weights, hybrid_checkpoint))
    print(f'ITS Image & Video Congestion UI running at http://127.0.0.1:{port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
