import argparse

from src.config import load_config


def main():
    parser = argparse.ArgumentParser(description='Evaluate a checkpoint on the frozen CPU development batch.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--sha256', help='Expected SHA-256 of the checkpoint file.')
    parser.add_argument('--output', required=True, help='A new output directory.')
    parser.add_argument('--video', action='store_true', help='Record the protocol’s two replay cases.')
    args = parser.parse_args()
    from src.evaluation import evaluate

    evaluate(load_config(args.config, args.seed), args.checkpoint, args.output, args.sha256, args.video)


if __name__ == '__main__':
    main()
