import argparse

from moe_prediction.config import DEFAULT_TRAINING_CONFIG, training_configs
from moe_prediction.trainer import run_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=DEFAULT_TRAINING_CONFIG, help='Training YAML (default: configs/train.yaml)')
    parser.add_argument('--prediction', help='Select an input from the training YAML, for example P1 or P0_1')
    parser.add_argument('--output', help='Override output_dir in YAML')
    parser.add_argument('--resume', nargs='?', const=True, help='Restore from output/last.pt or an explicit path')
    args = parser.parse_args()
    try:
        configs = training_configs(args.config, prediction=args.prediction)
    except ValueError as error:
        parser.error(str(error))
    cfg = next(iter(configs.values()))
    run_models(configs, args.output or cfg['output_dir'], args.resume)


if __name__ == '__main__':
    main()
