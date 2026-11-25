"""One-hidden-layer MLP for the previous-token input experiments."""
from torch import nn


class HiddenMLP512(nn.Module):
    def __init__(self, input_width, width=512, depth=1):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers.extend((nn.Linear(input_width, width), nn.GELU(), nn.Dropout(0.1)))
            input_width = width
        self.net = nn.Sequential(*layers, nn.Linear(width, 8 * 256))

    def forward(self, batch):
        hidden = batch['hidden']
        return self.net(hidden).reshape(*hidden.shape[:-1], 8, 256)


def build(prediction, model_path):
    return HiddenMLP512(prediction.input_width)
