from importlib import import_module


def build_model(model, prediction, model_path):
    if isinstance(model, str):
        module, _, factory = model.partition(':')
        return getattr(import_module(module), factory or 'build')(prediction, model_path)
    # Archived experiments keep their original configurable architectures.
    return import_module(f"{__name__}.{model['type']}").build(model, prediction, model_path)
