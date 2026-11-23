"""Original routers with a width-64 residual branch."""
from .router_residual import RouterResidual


def build(prediction, model_path):
    return RouterResidual(prediction, model_path, width=64)
