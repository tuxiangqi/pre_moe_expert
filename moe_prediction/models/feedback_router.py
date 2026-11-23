"""Router two-stage predictor."""
from .staged_feedback import StagedFeedback


def build(prediction, model_path):
    return StagedFeedback(prediction, router_feedback=True)
