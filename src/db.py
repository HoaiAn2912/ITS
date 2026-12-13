import pymysql
from .config import ROOT, db_config


def connect():
    return pymysql.connect(**db_config(), cursorclass=pymysql.cursors.DictCursor)


def _column_exists(cur, db_name, table, column):
    cur.execute(
        'SELECT 1 FROM information_schema.columns '
        'WHERE table_schema=%s AND table_name=%s AND column_name=%s LIMIT 1',
        (db_name, table, column),
    )
    return cur.fetchone() is not None


def _apply_v3_migrations(cur, db_name):
    # 1. Widen rigid ENUM dataset_source -> VARCHAR(64) so video/drone/RTSP cameras & frames can be ingested cleanly
    for table in ('cameras', 'images'):
        cur.execute(
            'SELECT DATA_TYPE AS data_type FROM information_schema.columns '
            'WHERE table_schema=%s AND table_name=%s AND column_name=%s',
            (db_name, table, 'dataset_source'),
        )
        row = cur.fetchone()
        if row and str(row['data_type']).lower() == 'enum':
            cur.execute(f'ALTER TABLE `{table}` MODIFY COLUMN dataset_source VARCHAR(64) NOT NULL')

    # 2. Add video_id, roi_id, preset columns to inference_jobs if missing
    if not _column_exists(cur, db_name, 'inference_jobs', 'video_id'):
        cur.execute('ALTER TABLE inference_jobs ADD COLUMN video_id BIGINT NULL AFTER camera_id')
    if not _column_exists(cur, db_name, 'inference_jobs', 'roi_id'):
        cur.execute('ALTER TABLE inference_jobs ADD COLUMN roi_id INT NULL AFTER video_id')
    if not _column_exists(cur, db_name, 'inference_jobs', 'preset'):
        cur.execute("ALTER TABLE inference_jobs ADD COLUMN preset VARCHAR(32) NOT NULL DEFAULT 'cctv' AFTER model_version")

    # 3. Add avg_flow_per_min to video_congestion_events if missing
    if not _column_exists(cur, db_name, 'video_congestion_events', 'avg_flow_per_min'):
        cur.execute(
            'ALTER TABLE video_congestion_events ADD COLUMN avg_flow_per_min DOUBLE NOT NULL DEFAULT 0 AFTER stopped_ratio'
        )


def init_db():
    cfg = db_config()
    name = cfg.pop('database')
    with pymysql.connect(**cfg) as conn:
        with conn.cursor() as cur:
            cur.execute(f'CREATE DATABASE IF NOT EXISTS `{name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci')
        conn.commit()
    with connect() as conn:
        with conn.cursor() as cur:
            for schema_file in ('sql/schema.sql', 'sql/schema_v2.sql', 'sql/schema_v3.sql'):
                path = ROOT / schema_file
                if not path.exists():
                    continue
                for statement in path.read_text(encoding='utf-8').split(';'):
                    if statement.strip():
                        cur.execute(statement)
            _apply_v3_migrations(cur, name)
            cur.executemany('INSERT INTO vehicle_classes(class_id,class_name,pcu_weight) VALUES (%s,%s,%s) '
                            'ON DUPLICATE KEY UPDATE class_name=VALUES(class_name),pcu_weight=VALUES(pcu_weight)',
                            [(0,'motorbike',.25),(1,'car',1.0),(2,'bus',2.0),(3,'truck',2.5)])
        conn.commit()
