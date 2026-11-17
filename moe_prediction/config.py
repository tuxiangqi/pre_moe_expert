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
    parent = cfg.pop('base', None)
    return merge(load(path.parent / parent), cfg) if parent else cfg
