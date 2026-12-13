import csv
from pathlib import Path

from ..config import ROOT
from ..db import connect

COCO_TO_CLASS = {3:0, 2:1, 5:2, 7:3}


def autolabel_ds(weights='yolo11n.pt', conf=0.25, limit=None):
    from ultralytics import YOLO
    if not 0 < conf <= 1:
        raise ValueError('conf must be in (0,1]')
    if limit is not None and limit <= 0:
        raise ValueError('limit must be positive')
    model = YOLO(weights)
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT i.image_id,i.file_path FROM images i WHERE i.dataset_source='image_ds' "
                        "AND i.quality_status='valid' AND i.autolabel_done=0 AND NOT EXISTS "
                        "(SELECT 1 FROM vehicle_annotations a WHERE a.image_id=i.image_id AND a.source='manual') ORDER BY i.image_id")
            images = cur.fetchall()
            if limit is not None:
                images = images[:limit]
            done = 0
            for img in images:
                result = model.predict(str(ROOT / img['file_path']), conf=conf, verbose=False)[0]
                rows = []
                for box in result.boxes:
                    cls = COCO_TO_CLASS.get(int(box.cls.item()))
                    if cls is None:
                        continue
                    x,y,w,h = (float(v) for v in box.xywhn[0].tolist())
                    rows.append((img['image_id'],cls,x,y,w,h,float(box.conf.item())))
                cur.executemany("INSERT INTO vehicle_annotations(image_id,class_id,x_center,y_center,width,height,confidence,source) "
                                "VALUES (%s,%s,%s,%s,%s,%s,%s,'yolo_auto')", rows)
                cur.execute('UPDATE images SET autolabel_done=1 WHERE image_id=%s',(img['image_id'],))
                conn.commit()
                done += 1
    return done


def export_review(output, rule_version='v1_pcu_area', limit=300):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT i.image_id,i.file_path,i.dataset_source,l.congestion_binary,l.congestion_level,'
                        'l.pcu_score,l.bbox_area_ratio,l.label_source FROM congestion_labels l '
                        'JOIN images i ON i.image_id=l.image_id WHERE l.rule_version=%s '
                        "ORDER BY (i.dataset_source='image_ds') DESC, ABS(l.pcu_score-6),i.image_id LIMIT %s",
                        (rule_version,limit))
            rows = cur.fetchall()
    with output.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=(list(rows[0])+['review_confirmed']) if rows else
                                ['image_id','file_path','dataset_source','congestion_binary','congestion_level',
                                 'pcu_score','bbox_area_ratio','label_source','review_confirmed'])
        writer.writeheader()
        writer.writerows([dict(row,review_confirmed=0) for row in rows])
    return len(rows)


def import_review(input_path, reviewer, rule_version='v1_pcu_area'):
    if not reviewer.strip() or len(reviewer) > 64:
        raise ValueError('reviewer must be 1-64 characters')
    with Path(input_path).open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    updates = []
    seen = set()
    for row in rows:
        if row.get('review_confirmed','0') != '1':
            continue
        image_id = int(row['image_id'])
        binary, level = int(row['congestion_binary']), int(row['congestion_level'])
        if image_id in seen or binary not in (0,1) or level not in (0,1,2) or (binary==1) != (level==2):
            raise ValueError(f'invalid or duplicate review row: {image_id}')
        seen.add(image_id)
        updates.append((binary,level,reviewer,image_id,rule_version))
    with connect() as conn:
        with conn.cursor() as cur:
            cur.executemany("UPDATE congestion_labels SET congestion_binary=%s,congestion_level=%s,"
                            "label_source='manual_verified',verified_by=%s,verified_at=NOW() "
                            "WHERE image_id=%s AND rule_version=%s", updates)
            if cur.rowcount != len(updates):
                raise ValueError('some image IDs have no label in this rule version')
        conn.commit()
    return len(updates)
