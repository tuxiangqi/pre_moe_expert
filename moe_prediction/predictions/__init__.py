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
    num_target_layers: int = 8

    @property
    def input_width(self):
        return (4096 if self.token_embedding else 2048) + self.extra_input_width


def load_prediction(name):
    return import_module(f'{__name__}.{name.lower()}').prediction


def resolve_prediction(spec):
    """Build a Prediction from a module name or an inline config mapping."""
    if isinstance(spec, Prediction):
        return spec
    if isinstance(spec, str):
        return load_prediction(spec)
    if 'target_start' in spec or 'hidden_layer' in spec:
        return Prediction(
            target_start=int(spec['target_start']),
            hidden_layer=int(spec['hidden_layer']),
            previous_token=bool(spec.get('previous_token', False)),
            token_embedding=bool(spec.get('token_embedding', False)),
            extra_input_width=int(spec.get('extra_input_width', 0)),
            num_target_layers=int(spec.get('num_target_layers', 8)),
        )
    return load_prediction(spec['module'])
