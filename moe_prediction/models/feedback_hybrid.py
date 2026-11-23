"""Hybrid two-stage predictor."""
from .staged_feedback import StagedFeedback


def build(prediction, model_path):
    return StagedFeedback(prediction, hidden_feedback=True, router_feedback=True)
