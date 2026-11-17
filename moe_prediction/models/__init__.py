from importlib import import_module


def build_model(config, module, model_path):
    # New architectures implement build(config, module, model_path) and forward(batch).
    name = config['type']
    if not name.isidentifier(): raise ValueError('Invalid model type')
    return import_module(f'moe_prediction.models.{name}').build(config, module, model_path)
