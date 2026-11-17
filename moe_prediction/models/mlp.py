"""Configurable MLP predictor, including the MLP-192 experiment."""
from .baseline import Baseline


def build(config, module, model_path):
    return Baseline(config, module, model_path)
