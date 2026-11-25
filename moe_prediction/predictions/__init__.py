"""Input plugins describe which captured features and target layers a run uses."""
from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class Prediction:
    target_start: int
    hidden_layer: int
    previous_token: bool = False
    token_embedding: bool = False
    extra_input_width: int = 0

    @property
    def input_width(self):
        return (4096 if self.token_embedding else 2048) + self.extra_input_width


def load_prediction(name):
    return import_module(f'{__name__}.{name.lower()}').prediction
