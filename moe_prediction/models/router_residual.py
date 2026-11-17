from .router_common import RouterPredictor

def build(config, module, model_path):
    return RouterPredictor(config, module, model_path, 'residual')
