import argparse
import json

from src.config import ROOT, read_json, write_json
from src.statistics import summarize


DEFAULT = ROOT / 'results/evidence/official_comparison'


def main():
    parser = argparse.ArgumentParser(description='Recompute paired statistics from existing episode JSON.')
    parser.add_argument('--protocol', default=DEFAULT / 'protocol.json')
    parser.add_argument('--episodes', nargs='+', default=[DEFAULT / 'episodes.json'])
    parser.add_argument('--output', help='Write results to a new JSON file instead of stdout.')
    args = parser.parse_args()
    episodes = {}
    for path in args.episodes:
        group = read_json(path)
        if group.keys() & episodes.keys():
            parser.error('Each input model must occur only once.')
        episodes.update(group)
    result = summarize(episodes, read_json(args.protocol))
    if args.output:
        write_json(args.output, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
