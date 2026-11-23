"""Run YAML experiments serially and update a CSV summary."""
import argparse
import csv
import json
import subprocess
import sys
import traceback
from pathlib import Path

from moe_prediction.config import training_configs
from moe_prediction.predictions import load_prediction


def result_row(experiment, name, cfg, results):
    prediction = cfg['prediction']
    module = prediction['module']
    model = cfg['model']
    row = {
        'experiment': experiment, 'status': 'ok', 'module': module, 'scheme': prediction.get('scheme'),
        'model': model if isinstance(model, str) else model['type'], 'preset': name,
    }
    if isinstance(model, dict):
        row['width'] = model.get('width', model.get('residual_width'))
    first_layer = int(module[1:]) * 8 if 'scheme' in prediction else load_prediction(module).target_start
    for split in ('validation', 'test'):
        for subset in ('all', 'decode'):
            metrics = results[split][subset]
            prefix = f'{split}_{subset}'
            row[f'{prefix}_recall_at_8'] = metrics['recall_at_8']
            for layer, recall in enumerate(metrics['per_layer_recall_at_8'] or [], start=first_layer):
                row[f'{prefix}_layer_{layer}_recall_at_8'] = recall
    return row


def run_experiment(path, name, out, prediction=None):
    if out.exists() and any(out.iterdir()):
        return [{'experiment': name, 'status': 'exists', 'error': 'Nonempty output directory; skipped'}]
    configs = training_configs(path, prediction=prediction)
    command = [sys.executable, str(Path(__file__).with_name('train.py')), '--config', path, '--output', str(out)]
    if prediction:
        command.extend(('--prediction', prediction))
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'console.log').open('w') as log:
        proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        return [{'experiment': name, 'status': 'failed',
                 'error': f'exit code {proc.returncode}; see {out / "console.log"}'}]
    grouped = len(configs) > 1
    return [
        result_row(name, preset, cfg, json.loads(((out / preset if grouped else out) / 'results.json').read_text()))
        for preset, cfg in configs.items()
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('configs', nargs='+')
    parser.add_argument('--prediction', help='Prediction to select from shared training YAMLs')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    names = [Path(path).stem for path in args.configs]
    if args.prediction:
        names = [f'{name}_{args.prediction}' for name in names]
    if len(set(names)) != len(names):
        raise ValueError('Config filenames must have unique stems')
    fields = ['experiment', 'status', 'module', 'scheme', 'model', 'preset', 'width', 'error']
    groups = [f'{split}_{subset}' for split in ('validation', 'test') for subset in ('all', 'decode')]
    fields += [f'{group}_recall_at_8' for group in groups]
    fields += [f'{group}_layer_{layer}_recall_at_8' for group in groups for layer in range(40)]
    rows = []
    for path, name in zip(args.configs, names):
        out = root / name
        try:
            new_rows = run_experiment(path, name, out, args.prediction)
        except Exception as exc:
            new_rows = [{'experiment': name, 'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}]
            out.mkdir(parents=True, exist_ok=True)
            with (out / 'console.log').open('a') as log:
                traceback.print_exc(file=log)
        rows.extend(new_rows)
        for row in new_rows:
            print(json.dumps(row), flush=True)
        with (root / 'summary.csv').open('w', newline='') as summary:
            writer = csv.DictWriter(summary, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
