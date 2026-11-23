"""Two residual blocks at width 256."""
from .resmlp import ResMLP


def build(prediction, model_path):
    return ResMLP(input_width=prediction.input_width, width=256, layers=2, dropout=0.1)
