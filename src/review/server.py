import hashlib
import json
import mimetypes
import math
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from ..config import ROOT, safe_version
from ..db import connect
from ..data.labeling import WEIGHTS, union_area

STATIC = Path(__file__).parent / 'static'
SOURCES = {'image_ds', 'archive_daytime', 'archive_nighttime', 'all'}
STATUSES = {'pending', 'verified', 'all'}
PAGE_SIZE = 24


class ReviewError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def label_version(row):
    fields = ('image_id', 'label_source', 'congestion_binary', 'congestion_level',
              'verified_by', 'verified_at')
    raw = json.dumps([str(row.get(key)) for key in fields], ensure_ascii=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def boxes_version(boxes):
    values = [[box[key] for key in ('annotation_id','class_id','x_center','y_center','width','height')]
              for box in boxes]
    return hashlib.sha256(json.dumps(values).encode('utf-8')).hexdigest()


def overlap_ratio(a, b):
    ax0, ay0 = a['x_center']-a['width']/2, a['y_center']-a['height']/2
    ax1, ay1 = ax0+a['width'], ay0+a['height']
    bx0, by0 = b['x_center']-b['width']/2, b['y_center']-b['height']/2
    bx1, by1 = bx0+b['width'], by0+b['height']
    intersection = max(0,min(ax1,bx1)-max(ax0,bx0))*max(0,min(ay1,by1)-max(ay0,by0))
    return intersection / (a['width']*a['height']+b['width']*b['height']-intersection)


def validate_box(payload):
    class_id = payload.get('class_id')
    if type(class_id) is not int or class_id not in (0,1,2,3):
        raise ReviewError('Loại xe không hợp lệ')
    box = {'class_id':class_id}
    for key in ('x_center','y_center','width','height'):
        value = payload.get(key)
        if type(value) not in (int,float) or not math.isfinite(value):
            raise ReviewError('Tọa độ khung không hợp lệ')
        box[key] = float(value)
    if box['width'] < .002 or box['height'] < .002:
        raise ReviewError('Khung quá nhỏ; hãy vẽ lại')
    if any(box[key] > 1 for key in ('width','height')) or any(
        box[center]-box[size]/2 < -1e-9 or box[center]+box[size]/2 > 1+1e-9
        for center,size in (('x_center','width'),('y_center','height'))
    ):
        raise ReviewError('Khung vượt ra ngoài ảnh')
    return box


def filters(source, status):
    if source not in SOURCES or status not in STATUSES:
        raise ReviewError('Bộ lọc không hợp lệ')
    clauses = ["i.quality_status='valid'", 'l.rule_version=%s']
    params = []
    if source != 'all':
        clauses.append('i.dataset_source=%s')
        params.append(source)
    if status != 'all':
        clauses.append('l.label_source=%s')
        params.append('manual_verified' if status == 'verified' else 'rule_auto')
    return ' AND '.join(clauses), params


def list_items(rule_version, source, status, page):
    if page < 1:
        raise ReviewError('Số trang không hợp lệ')
    where, extra = filters(source, status)
    params = [rule_version, *extra]
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT COUNT(*) AS n FROM images i JOIN congestion_labels l '
                        'ON l.image_id=i.image_id WHERE ' + where, params)
            total = cur.fetchone()['n']
            cur.execute('SELECT i.image_id,i.file_name,i.dataset_source,i.lighting_condition,'
                        'l.congestion_level,l.label_source FROM images i JOIN congestion_labels l '
                        'ON l.image_id=i.image_id WHERE ' + where +
                        ' ORDER BY i.image_id LIMIT %s OFFSET %s',
                        [*params, PAGE_SIZE, (page-1)*PAGE_SIZE])
            rows = cur.fetchall()
    return {'items': rows, 'page': page, 'page_size': PAGE_SIZE, 'total': total}


def get_item(rule_version, image_id):
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT i.image_id,i.file_name,i.dataset_source,i.lighting_condition,'
                        'i.width,i.height,l.congestion_binary,l.congestion_level,l.pcu_score,'
                        'l.bbox_area_ratio,l.total_vehicles,l.label_source,l.verified_by,l.verified_at '
                        'FROM images i JOIN congestion_labels l ON l.image_id=i.image_id '
                        "WHERE i.image_id=%s AND i.quality_status='valid' AND l.rule_version=%s",
                        (image_id, rule_version))
            row = cur.fetchone()
            if row is None:
                raise ReviewError('Không tìm thấy ảnh có nhãn', 404)
            cur.execute('SELECT annotation_id,class_id,x_center,y_center,width,height,confidence,source '
                        'FROM vehicle_annotations WHERE image_id=%s AND is_valid=1 '
                        'ORDER BY annotation_id', (image_id,))
            boxes = cur.fetchall()
    row['version'] = label_version(row)
    row['verified_at'] = str(row['verified_at']) if row['verified_at'] else None
    row['boxes_version'] = boxes_version(boxes)
    current_pcu = sum(WEIGHTS[box['class_id']] for box in boxes)
    current_area = union_area([(b['x_center'],b['y_center'],b['width'],b['height']) for b in boxes])
    row['metrics_stale'] = (row['total_vehicles'] != len(boxes) or
                            abs(row['pcu_score']-current_pcu) > 1e-9 or
                            abs(row['bbox_area_ratio']-current_area) > 1e-9)
    row['boxes'] = boxes
    row['image_url'] = f'/image/{image_id}'
    return row


def image_path(rule_version, image_id):
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT i.file_path,i.dataset_source FROM images i '
                        'JOIN congestion_labels l ON l.image_id=i.image_id '
                        "WHERE i.image_id=%s AND l.rule_version=%s AND i.quality_status='valid'",
                        (image_id, rule_version))
            row = cur.fetchone()
    if row is None:
        raise ReviewError('Không tìm thấy ảnh', 404)
    base = ROOT / ('data/image/ds' if row['dataset_source'] == 'image_ds'
                   else f'data/archive/{"daytime" if row["dataset_source"] == "archive_daytime" else "nighttime"}')
    path = (ROOT / row['file_path']).resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_file():
        raise ReviewError('Đường dẫn ảnh không hợp lệ', 404)
    return path


def save_review(rule_version, image_id, payload):
    reviewer = payload.get('reviewer')
    level = payload.get('congestion_level')
    version = payload.get('version')
    if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer.strip()) > 64:
        raise ReviewError('Tên người duyệt phải có 1–64 ký tự')
    if type(level) is not int or level not in (0, 1, 2):
        raise ReviewError('Mức nhãn phải là 0, 1 hoặc 2')
    if payload.get('confirmed') is not True:
        raise ReviewError('Cần xác nhận đã xem ảnh')
    if not isinstance(version, str) or len(version) != 64:
        raise ReviewError('Phiên bản nhãn không hợp lệ')
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT i.image_id,l.label_source,l.congestion_binary,l.congestion_level,'
                        'l.verified_by,l.verified_at FROM images i '
                        'JOIN congestion_labels l ON l.image_id=i.image_id '
                        "WHERE i.image_id=%s AND l.rule_version=%s AND i.quality_status='valid' FOR UPDATE",
                        (image_id, rule_version))
            current = cur.fetchone()
            if current is None:
                raise ReviewError('Không tìm thấy ảnh có nhãn', 404)
            if label_version(current) != version:
                raise ReviewError('Nhãn đã thay đổi ở cửa sổ khác; hãy tải lại ảnh', 409)
            cur.execute("UPDATE congestion_labels SET congestion_binary=%s,congestion_level=%s,"
                        "label_source='manual_verified',verified_by=%s,verified_at=NOW(6) "
                        'WHERE image_id=%s AND rule_version=%s',
                        (int(level == 2), level, reviewer.strip(), image_id, rule_version))
        conn.commit()
    return get_item(rule_version, image_id)


def add_box(rule_version, image_id, payload):
    box = validate_box(payload)
    version = payload.get('boxes_version')
    if not isinstance(version, str) or len(version) != 64:
        raise ReviewError('Phiên bản khung không hợp lệ')
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT i.image_id FROM images i JOIN congestion_labels l '
                        'ON l.image_id=i.image_id WHERE i.image_id=%s AND l.rule_version=%s '
                        "AND i.quality_status='valid' FOR UPDATE", (image_id,rule_version))
            if cur.fetchone() is None:
                raise ReviewError('Không tìm thấy ảnh có nhãn', 404)
            cur.execute('SELECT annotation_id,class_id,x_center,y_center,width,height '
                        'FROM vehicle_annotations WHERE image_id=%s AND is_valid=1 '
                        'ORDER BY annotation_id FOR UPDATE', (image_id,))
            current = cur.fetchall()
            if boxes_version(current) != version:
                raise ReviewError('Khung xe đã thay đổi ở cửa sổ khác; hãy tải lại ảnh', 409)
            if any(overlap_ratio(box, other) >= .85 for other in current):
                raise ReviewError('Khung mới gần trùng khung đang có; không thể đếm xe hai lần', 409)
            cur.execute('INSERT INTO vehicle_annotations '
                        '(image_id,class_id,x_center,y_center,width,height,confidence,source,is_valid) '
                        "VALUES (%s,%s,%s,%s,%s,%s,NULL,'manual',1)",
                        (image_id,box['class_id'],box['x_center'],box['y_center'],
                         box['width'],box['height']))
        conn.commit()
    return get_item(rule_version, image_id)


def serve(rule_version='v1_pcu_area', port=8765):
    safe_version(rule_version)
    if not 1 <= port <= 65535:
        raise ValueError('port must be between 1 and 65535')
    token = secrets.token_hex(32)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, body, content_type='application/json; charset=utf-8'):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False, default=str).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def route(self):
            host = self.headers.get('Host', '')
            if host not in (f'127.0.0.1:{port}', f'localhost:{port}'):
                raise ReviewError('Host không hợp lệ', 403)
            url = urlsplit(self.path)
            path = url.path
            if self.command == 'GET':
                if path == '/api/session':
                    return self.respond(200, {'token': token, 'rule_version': rule_version})
                if path == '/api/items':
                    args = parse_qs(url.query)
                    try:
                        page = int(args.get('page', ['1'])[0])
                    except ValueError as exc:
                        raise ReviewError('Số trang không hợp lệ') from exc
                    return self.respond(200, list_items(rule_version,args.get('source',['image_ds'])[0],
                                                        args.get('status',['pending'])[0],page))
                if path.startswith('/api/item/') or path.startswith('/image/'):
                    try:
                        image_id = int(path.rsplit('/', 1)[1])
                    except ValueError as exc:
                        raise ReviewError('ID ảnh không hợp lệ') from exc
                    if image_id <= 0:
                        raise ReviewError('ID ảnh không hợp lệ')
                    if path.startswith('/api/item/'):
                        return self.respond(200, get_item(rule_version,image_id))
                    file = image_path(rule_version,image_id)
                    mime = mimetypes.guess_type(file.name)[0]
                    if mime not in ('image/jpeg','image/png','image/webp'):
                        raise ReviewError('Định dạng ảnh không hỗ trợ', 404)
                    return self.respond(200, file.read_bytes(), mime)
                files = {'/':'index.html','/app.js':'app.js','/style.css':'style.css','/boxes.css':'boxes.css'}
                if path in files:
                    file = STATIC / files[path]
                    mime = {'/':'text/html; charset=utf-8','/app.js':'text/javascript; charset=utf-8',
                            '/style.css':'text/css; charset=utf-8','/boxes.css':'text/css; charset=utf-8'}[path]
                    return self.respond(200,file.read_bytes(),mime)
            elif self.command == 'POST' and path.startswith('/api/item/'):
                if self.headers.get('X-Review-Token') != token:
                    raise ReviewError('Token không hợp lệ', 403)
                origin = self.headers.get('Origin')
                if origin and origin not in (f'http://127.0.0.1:{port}',f'http://localhost:{port}'):
                    raise ReviewError('Origin không hợp lệ', 403)
                if self.headers.get('Content-Type','').split(';')[0].strip() != 'application/json':
                    raise ReviewError('Chỉ nhận JSON')
                try:
                    length = int(self.headers.get('Content-Length','0'))
                    parts = path.strip('/').split('/')
                    if len(parts) not in (3,4) or parts[:2] != ['api','item'] or (len(parts) == 4 and parts[3] != 'boxes'):
                        raise ValueError('invalid route')
                    image_id = int(parts[2])
                except ValueError as exc:
                    raise ReviewError('Yêu cầu không hợp lệ') from exc
                if not 0 < length <= 4096 or image_id <= 0:
                    raise ReviewError('Yêu cầu không hợp lệ')
                try:
                    payload = json.loads(self.rfile.read(length))
                except (ValueError, UnicodeDecodeError) as exc:
                    raise ReviewError('JSON không hợp lệ') from exc
                if not isinstance(payload, dict):
                    raise ReviewError('JSON không hợp lệ')
                if len(parts) == 4:
                    return self.respond(200, add_box(rule_version,image_id,payload))
                return self.respond(200, save_review(rule_version,image_id,payload))
            raise ReviewError('Không tìm thấy', 404)

        def do_GET(self):
            self.handle_request()

        def do_POST(self):
            self.handle_request()

        def handle_request(self):
            try:
                self.route()
            except ReviewError as exc:
                self.respond(exc.status, {'error': str(exc)})
            except Exception:
                self.log_exception()
                self.respond(500, {'error': 'Lỗi máy chủ; xem log terminal'})

        def log_exception(self):
            import logging
            logging.exception('Review UI request failed')

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Review UI: http://127.0.0.1:{port} (Ctrl+C to stop)', flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
