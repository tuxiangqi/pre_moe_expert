"""Frozen token embeddings shared by the P0 predictors."""
import json
from pathlib import Path
from torch import nn
from safetensors import safe_open


def load_embedding(model_path, expected_dim=None):
    root = Path(model_path)
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    candidates = (
        'model.language_model.embed_tokens.weight',
        'model.embed_tokens.weight',
        'transformer.wte.weight',
    )
    key = next((c for c in candidates if c in index), None)
    if key is None:
        raise KeyError(f'No embedding weight found in {root / "model.safetensors.index.json"}')
    with safe_open(root / index[key], framework='pt', device='cpu') as f:
        weight = f.get_tensor(key)
    if expected_dim is not None and weight.shape[1] != expected_dim:
        raise ValueError(f'Unexpected embedding dimension {weight.shape[1]} != {expected_dim}')
    return nn.Embedding.from_pretrained(weight, freeze=True)
