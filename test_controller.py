""" Test controller """
import argparse
from os.path import join, exists
from utils.misc import RolloutGenerator
from utils.world_model import controller_dir
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--logdir', type=str, help='Where models are stored.')
parser.add_argument('--world-model', type=str, default='mdrnn',
                    choices=['mdrnn', 'transformer'],
                    help='Which latent dynamics model to evaluate against.')
args = parser.parse_args()

ctrl_file = join(controller_dir(args.logdir, args.world_model), 'best.tar')

assert exists(ctrl_file),\
    "Controller was not trained..."

device = torch.device('cpu')

generator = RolloutGenerator(args.logdir, device, 1000,
                             world_model=args.world_model)

with torch.no_grad():
    generator.rollout(None)
