from collections import defaultdict
import math

import numpy as np

from ..config import SETTINGS
from ..db import connect

WEIGHTS = (0.25, 1.0, 2.0, 2.5)


def union_area(boxes, grid=100):
    mask = np.zeros((grid,grid), dtype=bool)
    for x,y,w,h in boxes:
        x0 = max(0, math.floor((x-w/2)*grid))
        x1 = min(grid, math.ceil((x+w/2)*grid))
        y0 = max(0, math.floor((y-h/2)*grid))
        y1 = min(grid, math.ceil((y+h/2)*grid))
        mask[y0:y1,x0:x1] = True
    return float(mask.mean())


def compute_labels(rule_version='v1_pcu_area'):
    cfg = SETTINGS['labeling']
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT image_id,camera_id,dataset_source,lighting_condition,is_representative "
                        "FROM images WHERE quality_status='valid'")
            images = cur.fetchall()
            cur.execute('SELECT a.image_id,a.class_id,a.x_center,a.y_center,a.width,a.height '
                        'FROM vehicle_annotations a JOIN images i ON i.image_id=a.image_id '
                        "WHERE a.is_valid=1 AND i.quality_status='valid'")
            annotations = defaultdict(list)
            for a in cur.fetchall():
                annotations[a['image_id']].append(a)
            records = []
            for img in images:
                ann = annotations[img['image_id']]
                counts = [sum(a['class_id']==k for a in ann) for k in range(4)]
                pcu = sum(counts[k]*WEIGHTS[k] for k in range(4))
                area = union_area([(a['x_center'],a['y_center'],a['width'],a['height']) for a in ann], cfg['grid_size'])
                records.append((img,counts,pcu,area))
            camera_groups = defaultdict(list)
            light_groups = defaultdict(list)
            for img,_,pcu,area in records:
                if img['is_representative']:
                    camera_groups[img['camera_id']].append((pcu,area))
                    light_groups[img['lighting_condition']].append((pcu,area))
            def thresholds(groups):
                return {key: np.percentile(np.asarray(values,dtype=float),[50,75],axis=0)
                        for key,values in groups.items() if values}
            camera_thresholds = thresholds(camera_groups)
            light_thresholds = thresholds(light_groups)
            rows = []
            for img,counts,pcu,area in records:
                group = camera_groups[img['camera_id']]
                cuts = (camera_thresholds[img['camera_id']] if len(group) >= cfg['camera_min_samples']
                        else light_thresholds.get(img['lighting_condition'], np.zeros((2,2))))
                p50,a50 = cuts[0]
                p75,a75 = cuts[1]
                congested = int((pcu >= p75 and pcu >= cfg['min_pcu']) or
                                (area >= a75 and area >= cfg['min_area']))
                level = 2 if congested else 1 if (pcu >= p50 or area >= a50) and (pcu > 0 or area > 0) else 0
                rows.append((img['image_id'],rule_version,*counts,sum(counts),pcu,area,congested,level))
            cur.executemany('INSERT INTO congestion_labels(image_id,rule_version,motorbike_count,car_count,bus_count,'
                            'truck_count,total_vehicles,pcu_score,bbox_area_ratio,congestion_binary,congestion_level) '
                            'VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON DUPLICATE KEY UPDATE '
                            'motorbike_count=VALUES(motorbike_count),car_count=VALUES(car_count),bus_count=VALUES(bus_count),'
                            'truck_count=VALUES(truck_count),total_vehicles=VALUES(total_vehicles),'
                            'pcu_score=VALUES(pcu_score),bbox_area_ratio=VALUES(bbox_area_ratio),'
                            "congestion_binary=IF(label_source='manual_verified',congestion_binary,VALUES(congestion_binary)),"
                            "congestion_level=IF(label_source='manual_verified',congestion_level,VALUES(congestion_level))", rows)
        conn.commit()
    return len(rows)
