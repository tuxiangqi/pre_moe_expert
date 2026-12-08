"""One-hidden-layer MLP for the previous-token input experiments."""
from torch import nn


class HiddenMLP512(nn.Module):
    def __init__(self, input_width, width=512, depth=1, num_layers=8, num_experts=256):
        super().__init__()
        self.num_layers = num_layers
        self.num_experts = num_experts
        layers = []
        for _ in range(depth):
            layers.extend((nn.Linear(input_width, width), nn.GELU(), nn.Dropout(0.1)))
            input_width = width
        self.net = nn.Sequential(*layers, nn.Linear(width, num_layers * num_experts))

    def forward(self, batch):
        hidden = batch['hidden']
        return self.net(hidden).reshape(*hidden.shape[:-1], self.num_layers, self.num_experts)


def build(prediction, model_path):
    return HiddenMLP512(
        prediction.input_width,
        num_layers=getattr(prediction, 'num_target_layers', 8),
        num_experts=getattr(prediction, 'num_experts', 256),
    )
