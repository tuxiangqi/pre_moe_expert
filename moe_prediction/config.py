from pathlib import Path
import yaml

DEFAULT_TRAINING_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'train.yaml'


def merge(a, b):
    result = dict(a)
    for k, v in b.items():
        result[k] = merge(result[k], v) if isinstance(v, dict) and isinstance(result.get(k), dict) else v
    return result


def load(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text()) or {}
    parent = cfg.pop('base', None)
    for name, filename in cfg.pop('includes', {}).items():
        cfg[name] = merge(load(path.parent / filename), cfg.get(name, {}))
    return merge(load(path.parent / parent), cfg) if parent else cfg


def training_configs(path, *, prediction=None):
    """Resolve one prediction group into the effective config for each experiment."""
    cfg = load(path)
    losses = cfg.pop('losses', {})
    schedulers = cfg.pop('schedulers', {})
    tasks = cfg.pop('predictions', None)
    if tasks is not None:
        if prediction not in tasks:
            raise ValueError(f'Select a prediction with --prediction (choices: {", ".join(tasks)})')
        cfg = merge(cfg, tasks[prediction])
        pred_cfg = cfg.get('prediction')
        cfg['prediction'] = {**(pred_cfg if isinstance(pred_cfg, dict) else {}), 'module': prediction}
        cfg.setdefault('output_dir', f'runs/{prediction}')
    models = cfg.pop('models', None)
    if models is None:
        name = cfg['model_name'] if 'model_name' in cfg else cfg['model']['type']
        return {name: cfg}

    configs = {}
    for name, spec in models.items():
        if isinstance(spec, str):
            spec = {'path': spec}
        overrides = {key: value for key, value in spec.items() if key != 'path'}
        experiment = merge(cfg, {**overrides, 'model': spec['path'], 'model_name': name})
        loss = experiment['loss']
        if isinstance(loss, str):
            if loss not in losses:
                raise ValueError(f'{name}: unknown loss recipe {loss!r}')
            experiment['loss'] = dict(losses[loss])
        training = experiment['training']
        experiment['training'] = merge(schedulers.get(training['scheduler'], {}), training)
        configs[name] = experiment
    return configs
