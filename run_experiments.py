"""Run independent YAML experiments serially and continuously update a CSV summary."""
import argparse
import csv
import json
import subprocess
import sys
import traceback
from pathlib import Path
from moe_prediction.config import load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('configs', nargs='+')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    names = [Path(path).stem for path in args.configs]
    if len(set(names)) != len(names): raise ValueError('Config filenames must have unique stems')
    fields = ['experiment', 'status', 'module', 'scheme', 'model', 'width', 'error']
    fields += [f'{split}_{stage}_recall_at_8' for split in ('validation','test') for stage in ('all','decode')]
    fields += [f'{split}_{stage}_layer_{layer}_recall_at_8' for split in ('validation','test') for stage in ('all','decode') for layer in range(40)]
    rows = []
    for config, name in zip(args.configs, names):
        out = root/name
        row = {'experiment': name}
        try:
            cfg = load(config)
            row.update(module=cfg['prediction']['module'], scheme=cfg['prediction']['scheme'],
                       model=cfg['model']['type'], width=cfg['model']['width'])
            if out.exists() and any(out.iterdir()):
                row.update(status='exists', error='Nonempty output directory; skipped')
            else:
                out.mkdir(parents=True, exist_ok=True)
                with (out/'console.log').open('w') as log:
                    proc = subprocess.run([sys.executable, str(Path(__file__).parent/'train.py'), '--config', config,
                                           '--output', str(out)], stdout=log, stderr=subprocess.STDOUT)
                row['status'] = 'ok' if proc.returncode == 0 else 'failed'
                if proc.returncode:
                    row['error'] = f'exit code {proc.returncode}; see {out / "console.log"}'
                else:
                    result = json.loads((out/'results.json').read_text())
                    for split in ('validation', 'test'):
                        for stage in ('all', 'decode'):
                            metric = result[split][stage]
                            row[f'{split}_{stage}_recall_at_8'] = metric['recall_at_8']
                            for i, recall in enumerate(metric['per_layer_recall_at_8'] or []):
                                layer = int(cfg['prediction']['module'][1:])*8+i
                                row[f'{split}_{stage}_layer_{layer}_recall_at_8'] = recall
        except Exception as exc:
            row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            out.mkdir(parents=True, exist_ok=True)
            with (out/'console.log').open('a') as log: traceback.print_exc(file=log)
        rows.append(row); print(json.dumps(row), flush=True)
        with (root/'summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)

if __name__ == '__main__': main()
