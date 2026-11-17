"""Train multiple architectures sharing one module/input on a single device."""
import argparse
import json
from pathlib import Path
import yaml
from moe_prediction.config import load
from moe_prediction.grouped import run_group, validate_group, project_output


def read_group(path):
    path = Path(path).resolve()
    group = yaml.safe_load(path.read_text())
    models = group.get('models')
    if not isinstance(models, dict) or not models:
        raise ValueError('Group YAML requires models: {experiment_name: config_path}')
    for name in models:
        if not isinstance(name,str) or not name.isidentifier():
            raise ValueError('Experiment names must be Python identifiers')
    configs = {name:load(path.parent / filename) for name,filename in models.items()}
    validate_group(configs)
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',help='Project-local path; defaults to runs/grouped/<group name>')
    parser.add_argument('--resume',action='store_true',help='Resume the entire group from output/last.pt')
    parser.add_argument('--allow-batch-size-change','--allow-loader-settings-change',action='store_true',help='Explicitly allow batch size, worker count and prefetch changes on resume; preserve exact sample cursor')
    parser.add_argument('--dry-run',action='store_true',help='Validate configuration without loading data or allocating a GPU')
    args = parser.parse_args()
    configs = read_group(args.config)
    output = args.output or f'runs/grouped/{Path(args.config).stem}'
    output = project_output(output)
    if args.dry_run:
        first = next(iter(configs.values()))
        print(json.dumps(dict(output=str(output), prediction=first['prediction'],
                             models={n:c['model'] for n,c in configs.items()}),indent=2))
    else:
        run_group(configs, output, args.resume, allow_batch_size_change=args.allow_batch_size_change)


if __name__=='__main__': main()
