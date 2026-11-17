import argparse
from moe_prediction.config import load
from moe_prediction.trainer import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', help='Override output_dir in YAML')
    parser.add_argument('--resume')
    args = parser.parse_args()
    cfg = load(args.config)
    run(cfg, args.output or cfg['output_dir'], args.resume)
