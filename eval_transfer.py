"""Evaluate a trained controller in the real CarRacing-v0 environment.

Every architecture is evaluated with the same protocol: with ``--seed S``,
track ``k`` is played under ``numpy.random.seed(S + k)``, so track ``k`` is the
same track for the LSTM baseline and for the Transformer. A rollout runs until
the environment terminates or ``--time-limit`` steps are reached, and the
reported number is the cumulative reward of the episode.
"""
import argparse
import json
import os

import numpy as np
import torch

from utils.misc import RolloutGenerator
from utils.world_model import DEFAULT_WORLD_MODEL


def parse_args():
    parser = argparse.ArgumentParser("Controller transfer evaluation")
    parser.add_argument('--logdir', type=str, required=True,
                        help="Experiment directory, holding vae/, the world "
                             "model directories and the controllers.")
    parser.add_argument('--world-model', type=str, default=DEFAULT_WORLD_MODEL,
                        choices=['mdrnn', 'transformer'],
                        help="Which trained controller to evaluate.")
    parser.add_argument('--n', type=int, default=20,
                        help="Number of tracks (episodes) to evaluate.")
    parser.add_argument('--seed', type=int, default=0,
                        help="Track k is played under seed + k.")
    parser.add_argument('--time-limit', type=int, default=1000,
                        help="Maximum number of steps per episode.")
    parser.add_argument('--device', type=str, default=None,
                        help="'cuda' or 'cpu' (default: cuda when available).")
    parser.add_argument('--out', type=str, default=None,
                        help="Optional JSON file for the per-track returns.")
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device(args.device if args.device is not None else
                          ('cuda' if torch.cuda.is_available() else 'cpu'))
    torch.manual_seed(args.seed)

    generator = RolloutGenerator(args.logdir, device, args.time_limit,
                                 world_model=args.world_model)

    returns = []
    for k in range(args.n):
        np.random.seed(args.seed + k)  # the same track for every architecture
        with torch.no_grad():
            episode_return = -generator.rollout(None)
        returns.append(episode_return)
        print('track %3d  return %8.1f' % (k, episode_return), flush=True)

    returns = np.asarray(returns, dtype=np.float64)
    summary = {
        'logdir': os.path.abspath(args.logdir),
        'world_model': args.world_model,
        'n': int(args.n),
        'seed': int(args.seed),
        'time_limit': int(args.time_limit),
        'mean': float(returns.mean()),
        'std': float(returns.std()),
        'max': float(returns.max()),
        'min': float(returns.min()),
        'returns': [float(r) for r in returns],
    }

    print('MEAN %.1f  STD %.1f  MAX %.1f  MIN %.1f'
          % (summary['mean'], summary['std'], summary['max'],
             summary['min']), flush=True)

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir and not os.path.isdir(out_dir):
            os.makedirs(out_dir)
        with open(args.out, 'w') as handle:
            json.dump(summary, handle, indent=2)
        print('wrote %s' % args.out)


if __name__ == '__main__':
    main()
