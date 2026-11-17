"""Build exact, contiguous per-request inputs; publish each file atomically.

Use a fresh cache directory for each immutable source dataset version.
Run once before training, preferably onto node-local SSD, not once per GPU.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def prepare(path, output, fields, chunk=4096):
    meta = json.loads((path / 'meta.json').read_text())
    n = meta['prompt_len'] + meta['generated_len']
    directory = output / path.parent.name / path.name
    directory.mkdir(parents=True, exist_ok=True)
    for field in fields:
        scores = field == 'scores_l39'
        dtype = np.float32 if scores else np.uint16
        width = 256 if scores else 2048
        target = directory / f'{field}.npy'
        if target.exists():
            arr = np.load(target, mmap_mode='r')
            if arr.shape != (n, width) or arr.dtype != np.dtype(dtype):
                raise ValueError(f'Invalid existing cache: {target}')
            continue
        source = np.memmap(path / ('expert_scores.bin' if scores else 'hidden_states.bin'),
                           dtype=dtype, mode='r', shape=(n, 40, 256) if scores else (n, 8, 2048))
        slot = 39 if scores else int(field.removeprefix('hidden_s'))
        temporary = target.with_suffix(f'.{os.getpid()}.tmp.npy')
        try:
            arr = np.lib.format.open_memmap(temporary, mode='w+', dtype=dtype, shape=(n, width))
            for start in range(0, n, chunk):
                arr[start:start+chunk] = source[start:start+chunk, slot]
            arr.flush()
            del arr
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--fields', nargs='+', choices=['scores_l39'] + [f'hidden_s{i}' for i in range(8)], required=True)
    parser.add_argument('--limit', type=int, help='Only prepare this many requests for a benchmark')
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    paths = sorted(p.parent for p in root.glob('*/*/meta.json'))
    if args.limit is not None:
        paths = paths[:args.limit]
    for index, path in enumerate(paths):
        prepare(path, output, args.fields)
        print(json.dumps({'done': index + 1, 'total': len(paths), 'request': str(path)}), flush=True)


if __name__ == '__main__':
    main()
