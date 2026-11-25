"""Fixed architectures for capacity comparisons."""
from functools import partial

from .hidden_mlp512 import HiddenMLP512
from .resmlp import ResMLP
from .staged_feedback import StagedFeedback


def build_mlp(prediction, model_path, *, width, depth=1):
    return HiddenMLP512(prediction.input_width, width, depth)


def build_resmlp(prediction, model_path, *, width, depth=2):
    return ResMLP(prediction.input_width, width=width, layers=depth, dropout=0.1)


def build_feedback(prediction, model_path, *, width, depth=1, router_feedback=False):
    return StagedFeedback(prediction, width=width, backbone_blocks=depth, hidden_feedback=True,
                          router_feedback=router_feedback)


mlp768 = partial(build_mlp, width=768)
mlp1024 = partial(build_mlp, width=1024)
mlp1536 = partial(build_mlp, width=1536)

resmlp384 = partial(build_resmlp, width=384)
resmlp512 = partial(build_resmlp, width=512)
resmlp768 = partial(build_resmlp, width=768)

feedback_hybrid384 = partial(build_feedback, width=384, router_feedback=True)
feedback_hybrid512 = partial(build_feedback, width=512, router_feedback=True)
feedback_hybrid768 = partial(build_feedback, width=768, router_feedback=True)

feedback_hidden384 = partial(build_feedback, width=384)
feedback_hidden512 = partial(build_feedback, width=512)
feedback_hidden768 = partial(build_feedback, width=768)


mlp_width = mlp768
mlp_depth = partial(build_mlp, width=512, depth=7)
mlp_width_depth = partial(build_mlp, width=688, depth=2)

resmlp_width = partial(build_resmlp, width=376)
resmlp_depth = partial(build_resmlp, width=256, depth=10)
resmlp_width_depth = partial(build_resmlp, width=328, depth=4)

feedback_hybrid_width = partial(build_feedback, width=344, router_feedback=True)
feedback_hybrid_depth = partial(build_feedback, width=256, depth=4, router_feedback=True)
feedback_hybrid_width_depth = partial(build_feedback, width=304, depth=2, router_feedback=True)

feedback_hidden_width = partial(build_feedback, width=344)
feedback_hidden_depth = partial(build_feedback, width=256, depth=4)
feedback_hidden_width_depth = partial(build_feedback, width=304, depth=2)
