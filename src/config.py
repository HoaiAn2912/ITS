from pathlib import Path
import os
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
def load_env(path):
    if not path.exists():
        return
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip()
        if key.startswith('DB_'):
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))


load_env(ROOT / '.env')
SETTINGS = yaml.safe_load((ROOT / 'configs/default.yaml').read_text(encoding='utf-8'))
_inf_path = ROOT / 'configs/inference.yaml'
INFERENCE_SETTINGS = yaml.safe_load(_inf_path.read_text(encoding='utf-8')) if _inf_path.exists() else {}


def safe_version(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',value):
        raise ValueError('version must use letters, digits, underscore or hyphen (max 64)')
    return value


def db_config():
    name = os.getenv('DB_NAME', 'its_traffic_db')
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name):
        raise ValueError('DB_NAME must be a SQL identifier')
    return dict(host=os.getenv('DB_HOST', '127.0.0.1'), port=int(os.getenv('DB_PORT', '3306')),
                user=os.getenv('DB_USER', 'root'), password=os.getenv('DB_PASSWORD', ''),
                database=name, charset='utf8mb4', autocommit=False)
