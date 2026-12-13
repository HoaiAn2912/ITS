import csv
import json
import random
from collections import defaultdict

from ..config import ROOT, SETTINGS, safe_version
from ..db import connect


def split_export(split_version='v1_group_frame', strategy='group_frame', rule_version='v1_pcu_area'):
    safe_version(split_version)
    if strategy not in ('group_frame','group_camera'):
        raise ValueError('invalid strategy')
    cfg = SETTINGS['split']
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT COUNT(*) AS n FROM dataset_splits WHERE split_version=%s', (split_version,))
            if cur.fetchone()['n']:
                raise ValueError('split_version already exists; choose a new version')
            cur.execute('SELECT i.image_id,i.file_path,i.file_hash_sha256,i.dataset_source,i.camera_id,i.base_frame_id,'
                        'i.lighting_condition,l.congestion_binary,l.label_source FROM images i '
                        'JOIN congestion_labels l ON l.image_id=i.image_id AND l.rule_version=%s '
                        "WHERE i.quality_status='valid' AND i.is_representative=1 ORDER BY i.file_path", (rule_version,))
            rows = cur.fetchall()
            if not rows:
                raise ValueError('no labeled representative images')
            external = [r for r in rows if r['dataset_source']=='image_ds' and r['label_source']=='manual_verified']
            main = [r for r in rows if r['dataset_source']!='image_ds']
            if not main:
                raise ValueError('no archive images')
            # Identical content is only used once, even if filenames differ.
            used_hashes = set()
            unique = []
            for r in main:
                if r['file_hash_sha256'] not in used_hashes:
                    used_hashes.add(r['file_hash_sha256'])
                    unique.append(r)
            groups = defaultdict(list)
            for r in unique:
                key = r['camera_id'] if strategy=='group_camera' else (r['dataset_source'],r['camera_id'],r['base_frame_id'])
                groups[key].append(r)
            rng = random.Random(cfg['seed'])
            allocated = {name:[] for name in ('train','val','test','external_test')}
            if strategy == 'group_frame':
                strata = defaultdict(list)
                for key, items in groups.items():
                    strata[(items[0]['lighting_condition'],items[0]['congestion_binary'])].append(key)
                for keys in strata.values():
                    rng.shuffle(keys)
                    n = len(keys)
                    n_train = round(cfg['train']*n)
                    n_val = round(cfg['val']*n)
                    for j,key in enumerate(keys):
                        name = 'train' if j<n_train else 'val' if j<n_train+n_val else 'test'
                        allocated[name].extend(groups[key])
            else:
                keys = list(groups)
                rng.shuffle(keys)
                keys.sort(key=lambda k: len(groups[k]),reverse=True)
                targets = {'train':cfg['train']*len(unique),'val':cfg['val']*len(unique),'test':cfg['test']*len(unique)}
                for key in keys:
                    name = max(('train','val','test'),key=lambda n: targets[n]-len(allocated[n]))
                    allocated[name].extend(groups[key])
            allocated['external_test'] = external
            if not allocated['val'] or not allocated['test']:
                raise ValueError('too few groups for val/test split')
            records = [(split_version,r['image_id'],name) for name, items in allocated.items() for r in items]
            cur.executemany('INSERT INTO dataset_splits(split_version,image_id,split_name) VALUES (%s,%s,%s)',records)
            folder = ROOT / 'data/processed/manifests' / split_version
            if folder.exists():
                raise ValueError('manifest folder already exists; choose a new version')
            folder.mkdir(parents=True)
            (folder / 'metadata.json').write_text(json.dumps({'split_version':split_version,
                'strategy':strategy,'rule_version':rule_version,'seed':cfg['seed'],
                'counts':{name:len(items) for name,items in allocated.items()}},indent=2),encoding='utf-8')
            for name, items in allocated.items():
                with (folder / f'{name}.csv').open('w',encoding='utf-8',newline='') as f:
                    writer = csv.DictWriter(f,fieldnames=['image_id','file_path','dataset_source','camera_id',
                                                           'lighting_condition','congestion_binary'])
                    writer.writeheader()
                    writer.writerows([{k:r[k] for k in writer.fieldnames} for r in items])
        conn.commit()
    return {name:len(items) for name,items in allocated.items()}
