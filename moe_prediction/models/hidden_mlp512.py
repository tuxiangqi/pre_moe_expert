"""One-hidden-layer MLP for the previous-token input experiments."""
from torch import nn


class HiddenMLP512(nn.Module):
    def __init__(self, input_width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_width, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 8 * 256),
        )

    def forward(self, batch):
        hidden = batch['hidden']
        return self.net(hidden).reshape(*hidden.shape[:-1], 8, 256)


def build(prediction, model_path):
    return HiddenMLP512(prediction.input_width)
