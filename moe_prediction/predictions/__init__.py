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
    aux_prev_hidden_layer: int | None = None
    curr_router_layers: tuple[int, ...] = ()
    weighted_router_features: bool = False

    @property
    def base_hidden_streams(self):
        return 1 + int(self.token_embedding) + int(self.aux_prev_hidden_layer is not None)

    @property
    def input_width(self):
        return 2048 * self.base_hidden_streams + self.extra_input_width


def load_prediction(name):
    return import_module(f'{__name__}.{name.lower()}').prediction


def resolve_prediction(spec):
    """Build a Prediction from a module name or an inline config mapping."""
    if isinstance(spec, Prediction):
        return spec
    if isinstance(spec, str):
        return load_prediction(spec)
    if 'target_start' in spec or 'hidden_layer' in spec:
        target_start = int(spec['target_start'])
        hidden_layer = int(spec['hidden_layer'])
        previous_token = bool(spec.get('previous_token', False))
        aux_prev = spec.get('aux_prev_hidden_layer')
        aux_prev_hidden_layer = int(aux_prev) if aux_prev is not None else None
        curr_router_layers = tuple(int(x) for x in spec.get('curr_router_layers', ()))
        if aux_prev_hidden_layer is not None:
            if previous_token or not 0 <= aux_prev_hidden_layer < 40:
                raise ValueError('aux_prev_hidden_layer requires previous_token=False and layer in [0, 39]')
        if curr_router_layers:
            if previous_token or any(not (0 <= l <= hidden_layer and l < target_start) for l in curr_router_layers):
                raise ValueError('curr_router_layers must lie within [0, hidden_layer] and strictly before target_start')
        return Prediction(
            target_start=target_start,
            hidden_layer=hidden_layer,
            previous_token=previous_token,
            token_embedding=bool(spec.get('token_embedding', False)),
            extra_input_width=int(spec.get('extra_input_width', 0)),
            num_target_layers=int(spec.get('num_target_layers', 8)),
            aux_prev_hidden_layer=aux_prev_hidden_layer,
            curr_router_layers=curr_router_layers,
            weighted_router_features=bool(spec.get('weighted_router_features', False)),
        )
    return load_prediction(spec['module'])
