"""Frozen token embeddings shared by the P0 predictors."""
import json
from pathlib import Path
from torch import nn
from safetensors import safe_open


def load_embedding(model_path):
    root = Path(model_path)
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    key = 'model.language_model.embed_tokens.weight'
    with safe_open(root / index[key], framework='pt', device='cpu') as f:
        weight = f.get_tensor(key)
    if weight.shape[1] != 2048:
        raise ValueError('Unexpected embedding dimension')
    return nn.Embedding.from_pretrained(weight, freeze=True)
