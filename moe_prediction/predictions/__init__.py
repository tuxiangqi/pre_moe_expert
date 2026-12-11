from dataclasses import dataclass, replace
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
    aux_curr_hidden_layers: tuple[int, ...] = ()
    curr_router_layers: tuple[int, ...] = ()
    weighted_router_features: bool = False
    hidden_size: int = 2048
    num_experts: int = 256
    top_k: int = 8
    num_model_layers: int = 40
    hc_count: int = 1
    max_draft_len: int = 0

    @property
    def base_hidden_streams(self):
        return (
            self.hc_count
            * (1 + int(self.aux_prev_hidden_layer is not None) + len(self.aux_curr_hidden_layers))
            + int(self.token_embedding)
        )

    @property
    def input_width(self):
        return self.hidden_size * self.base_hidden_streams + self.extra_input_width


def load_prediction(name):
    return import_module(f'{__name__}.{name.lower()}').prediction


def resolve_prediction(spec, *, hidden_size=2048, num_experts=256, top_k=8, num_model_layers=40, hc_count=1):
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
        raw_aux_curr = spec.get('aux_curr_hidden_layers')
        if raw_aux_curr is None and spec.get('aux_curr_hidden_layer') is not None:
            raw_aux_curr = (spec['aux_curr_hidden_layer'],)
        aux_curr_hidden_layers = tuple(int(x) for x in (raw_aux_curr or ()))
        curr_router_layers = tuple(int(x) for x in spec.get('curr_router_layers', ()))
        resolved_layers = int(spec.get('num_model_layers', num_model_layers))
        if aux_prev_hidden_layer is not None:
            if previous_token or not 0 <= aux_prev_hidden_layer < resolved_layers:
                raise ValueError(
                    f'aux_prev_hidden_layer requires previous_token=False and layer in [0, {resolved_layers - 1}]'
                )
        if aux_curr_hidden_layers:
            if previous_token or any(not (0 <= l <= hidden_layer and l < target_start) for l in aux_curr_hidden_layers):
                raise ValueError(
                    'aux_curr_hidden_layers requires previous_token=False and layers in [0, hidden_layer] strictly before target_start'
                )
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
            aux_curr_hidden_layers=aux_curr_hidden_layers,
            curr_router_layers=curr_router_layers,
            weighted_router_features=bool(spec.get('weighted_router_features', False)),
            hidden_size=int(spec.get('hidden_size', hidden_size)),
            num_experts=int(spec.get('num_experts', num_experts)),
            top_k=int(spec.get('top_k', top_k)),
            num_model_layers=resolved_layers,
            hc_count=int(spec.get('hc_count', hc_count)),
            max_draft_len=int(spec.get('max_draft_len', 0)),
        )
    return load_prediction(spec['module'])


def with_model_metadata(prediction, *, hidden_size, num_experts, top_k, num_model_layers, hc_count=1, max_draft_len=None):
    if prediction is None:
        return None
    return replace(
        prediction,
        hidden_size=hidden_size,
        num_experts=num_experts,
        top_k=top_k,
        num_model_layers=num_model_layers,
        hc_count=hc_count,
        max_draft_len=prediction.max_draft_len if max_draft_len is None else int(max_draft_len),
    )
