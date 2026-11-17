"""Load built-in architectures or trusted, user-supplied Python model files."""
import hashlib
import sys
from importlib import import_module, util
from pathlib import Path


def build_model(config, module, model_path):
    if config.get('file'):
        path = Path(config['file']).resolve()
        spec = util.spec_from_file_location('custom_model_' + hashlib.sha256(str(path).encode()).hexdigest()[:16], path)
        if spec is None or spec.loader is None:
            raise ValueError(f'Cannot load model file: {path}')
        implementation = util.module_from_spec(spec)
        sys.modules[spec.name] = implementation
        try:
            spec.loader.exec_module(implementation)
        except Exception:
            sys.modules.pop(spec.name, None)
            raise
    else:
        name = config['type']
        if not name.isidentifier():
            raise ValueError('Invalid model type')
        implementation = import_module(f'moe_prediction.models.{name}')
    model = implementation.build(config, module, model_path)
    from torch import nn
    if not isinstance(model, nn.Module):
        raise TypeError('build(config, module, model_path) must return torch.nn.Module')
    return model
