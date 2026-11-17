from pathlib import Path
import yaml


def merge(a, b):
    result = dict(a)
    for k, v in b.items():
        result[k] = merge(result[k], v) if isinstance(v, dict) and isinstance(result.get(k), dict) else v
    return result


def load(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text()) or {}
    if cfg.get('model', {}).get('file'):
        cfg['model']['file'] = str((path.parent / cfg['model']['file']).resolve())
    parent = cfg.pop('base', None)
    return merge(load(path.parent / parent), cfg) if parent else cfg
