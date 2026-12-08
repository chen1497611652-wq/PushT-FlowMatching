import argparse

from src.config import load_config


def main():
    parser = argparse.ArgumentParser(description='Train a PushT velocity policy on CUDA.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--data', help='Existing PushT Zarr directory. Defaults to the configured data path.')
    parser.add_argument('--output', required=True, help='A new output directory.')
    args = parser.parse_args()
    from src.training import train

    train(load_config(args.config, args.seed), args.output, args.data)


if __name__ == '__main__':
    main()
