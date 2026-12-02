""" Evaluate a latent dynamics model (LSTM baseline or Transformer).

Two complementary numbers are reported, both on held-out rollouts and both
computed identically for every architecture:

Teacher forced (one-step):
    * ``gmm``  : GMM negative log-likelihood of the true next latent (nats,
                 same quantity as the training loss).
    * ``bce``  : terminality BCE.
    * ``mse``  : squared error of the mixture mean against the true next
                 latent, averaged over the latent dimensions. This is the
                 metric to quote for "how good is the prediction in latent
                 space" and it does not depend on the mixture parametrisation.

Rollout (multi-step, free running):
    * ``h{k}`` : latent MSE of the k-th imagined step when the model is fed its
                 own predicted latents from step 1 onwards. This measures
                 compounding error, which is exactly what the controller
                 suffers from during CMA-ES training / dreaming.

Usage (from the baseline directory):
    python eval_dynamics.py --logdir exp1
    python eval_dynamics.py --logdir exp1 --world-model transformer --horizon 32
Both models can be given at once to print a side by side comparison:
    python eval_dynamics.py --logdir exp1 --compare
"""
import argparse
from os.path import join

import numpy as np
import torch
import torch.nn.functional as f
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from data.loaders import RolloutSequenceDataset
from models.mdrnn import gmm_loss
from models.vae import VAE
from utils.misc import LSIZE, RED_SIZE, SIZE
from utils.world_model import LatentDynamics, load_checkpoint

parser = argparse.ArgumentParser("Latent dynamics evaluation")
parser.add_argument('--logdir', type=str, required=True,
                    help="Logdir containing the VAE and the world model(s).")
parser.add_argument('--world-model', type=str, default='mdrnn',
                    choices=['mdrnn', 'transformer'],
                    help="Which dynamics model to evaluate.")
parser.add_argument('--compare', action='store_true',
                    help="Evaluate every available architecture and print a "
                         "side by side comparison.")
parser.add_argument('--data', type=str, default='datasets/carracing',
                    help="Root of the rollout dataset.")
parser.add_argument('--seq-len', type=int, default=32,
                    help="Subsequence length used for the teacher forced pass.")
parser.add_argument('--horizon', type=int, default=16,
                    help="Number of free running steps for the rollout metric.")
parser.add_argument('--bsize', type=int, default=16, help="Batch size.")
parser.add_argument('--n-batches', type=int, default=20,
                    help="Number of test batches to evaluate (0 = all).")
parser.add_argument('--seed', type=int, default=1234, help="Random seed.")


def parse_args(argv=None):
    """ Parse the command line (also usable from tests). """
    return parser.parse_args(argv)


def get_device():
    """ Torch device used for the evaluation """
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# Module level values used by the helpers below; ``main`` sets them from the
# parsed arguments. Keeping them as globals mirrors the style of the baseline
# scripts and avoids threading five parameters through every helper.
args = None
device = get_device()


def load_vae(logdir):
    """ Frozen VAE used to encode the test rollouts """
    state = torch.load(join(logdir, 'vae', 'best.tar'), map_location=device)
    vae = VAE(3, LSIZE).to(device)
    vae.load_state_dict(state['state_dict'])
    vae.eval()
    return vae


def encode(vae, obs, next_obs):
    """ Encode observations, deterministic (mu) latents, unlike training.

    Using the mean instead of a sample removes one source of noise, so the
    comparison between architectures is not dominated by VAE sampling.
    """
    bsize, seq_len = obs.size(0), obs.size(1)
    with torch.no_grad():
        obs, next_obs = [
            f.interpolate(x.reshape(-1, 3, SIZE, SIZE), size=RED_SIZE,
                          mode='bilinear', align_corners=True)
            for x in (obs, next_obs)]
        latent_obs, latent_next_obs = [
            vae(x)[1].reshape(bsize, seq_len, LSIZE) for x in (obs, next_obs)]
    return latent_obs, latent_next_obs


def build_loader():
    """ Test loader; ``num_workers=0`` keeps the batch order deterministic. """
    transform = transforms.Lambda(
        lambda x: np.transpose(x, (0, 3, 1, 2)) / 255)
    dataset = RolloutSequenceDataset(args.data, args.seq_len, transform,
                                     train=False, buffer_size=10)
    return DataLoader(dataset, batch_size=args.bsize, num_workers=0)


def one_step_metrics(dynamics, latent_obs, action, latent_next_obs):
    """ Teacher forced losses / errors of a single batch """
    with torch.no_grad():
        mus, sigmas, logpi, _, ds = dynamics.forward_sequence(
            action.transpose(1, 0), latent_obs.transpose(1, 0))
        target = latent_next_obs.transpose(1, 0)
        gmm = gmm_loss(target, mus, sigmas, logpi)
        pred = LatentDynamics.predict_latent(mus, logpi)
        mse = f.mse_loss(pred, target)
        pi = logpi.exp().unsqueeze(-1)
        var = (pi * (sigmas ** 2 + mus ** 2)).sum(-2) - pred ** 2
        var = var.clamp(min=1e-6)
        nll_gauss = (.5 * (torch.log(2 * np.pi * var)
                           + (target - pred) ** 2 / var)).mean()
    del ds
    return float(gmm), float(mse), float(nll_gauss)


def rollout_errors(dynamics, latent_obs, action, latent_next_obs, horizon, warm=2):
    """ Free running multi-step latent MSE, indexed by steps ahead.

    For the first ``warm`` steps the model is fed real latents so that its
    recurrent state / attention window is in a realistic regime. From then on
    it consumes its own mixture-mean prediction, which is exactly what happens
    when the controller is trained inside the model. ``errors[k]`` is the MSE
    of the (k+1)-th imagined step, so ``errors[0]`` is the one-step-ahead error
    and ``errors[-1]`` shows how much error compounds over the horizon.
    """
    steps = max(min(horizon, latent_obs.size(1) - warm), 1)
    errors = np.zeros(steps)

    warm = min(warm, latent_obs.size(1) - steps)
    bsize = latent_obs.size(0)

    with torch.no_grad():
        for i in range(bsize):
            hidden = dynamics.initial_hidden(1, device)

            for t in range(warm):
                _, _, _, _, _, hidden = dynamics.step(
                    action[i:i + 1, t], latent_obs[i:i + 1, t], hidden)

            # Real latent reached after the warm-up context.
            z = latent_obs[i:i + 1, warm]

            for k in range(steps):
                t = warm + k
                mus, _, logpi, _, _, hidden = dynamics.step(
                    action[i:i + 1, t], z, hidden)
                pred = LatentDynamics.predict_latent(mus, logpi)
                target = latent_next_obs[i:i + 1, t]
                errors[k] += float(f.mse_loss(pred, target))
                z = pred

    return errors / bsize


def evaluate(world_model, vae):
    """ Full evaluation of one architecture, returns a dict of metrics """
    state = load_checkpoint(args.logdir, world_model, device=device)
    dynamics = LatentDynamics(state, device)
    print("\n=== {} ({}) epoch={} ===".format(
        world_model, type(dynamics.module).__name__, state.get('epoch')))

    loader = build_loader()
    loader.dataset.load_next_buffer()

    gmm_sum, mse_sum, nll_sum, n = 0., 0., 0., 0
    roll_sum = np.zeros(max(min(args.horizon, args.seq_len - 2), 1))

    for i, data in enumerate(tqdm(loader, desc="evaluating {}".format(world_model))):
        if args.n_batches and i >= args.n_batches:
            break
        obs, action, _, _, next_obs = [arr.to(device) for arr in data]
        latent_obs, latent_next_obs = encode(vae, obs, next_obs)

        gmm, mse, nll_gauss = one_step_metrics(
            dynamics, latent_obs, action, latent_next_obs)
        gmm_sum += gmm
        mse_sum += mse
        nll_sum += nll_gauss
        n += 1

        roll_sum += rollout_errors(dynamics, latent_obs, action,
                                   latent_next_obs, roll_sum.size)

    results = {
        'arch': world_model,
        'gmm': gmm_sum / n,
        'latent_mse': mse_sum / n,
        'gauss_nll': nll_sum / n,
    }
    # Report a few representative horizons rather than every step.
    for k in (1, 4, 8, 16):
        if k <= roll_sum.size:
            results['h{}'.format(k)] = float(roll_sum[k - 1] / n)

    for key, value in results.items():
        if key != 'arch':
            print("  {:12s} {:10.4f}".format(key, value))
    return results


def compare(available, vae):
    """ Evaluate every available architecture and print a comparison table """
    all_results = [evaluate(arch, vae) for arch in available]

    if len(all_results) > 1:
        keys = [k for k in all_results[0] if k != 'arch']
        header = "{:14s}".format('metric') + ''.join(
            "{:>16s}".format(r['arch']) for r in all_results)
        print("\n" + header)
        print("-" * len(header))
        for key in keys:
            row = "{:14s}".format(key)
            for result in all_results:
                row += "{:16.4f}".format(result.get(key, float('nan')))
            print(row)
    return all_results


def available_world_models(logdir):
    """ Architectures with a checkpoint in ``logdir`` """
    found = []
    for arch in ('mdrnn', 'transformer'):
        try:
            load_checkpoint(logdir, arch, device='cpu')
            found.append(arch)
        except AssertionError:
            print("skipping {}: no checkpoint in {}".format(arch, logdir))
    return found


def main(argv=None):
    """ Entry point: parse arguments, seed, evaluate. """
    global args, device  # pylint: disable=global-statement

    args = parse_args(argv)
    device = get_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    vae = load_vae(args.logdir)

    if args.compare:
        available = available_world_models(args.logdir)
        if not available:
            print("No world model found in {}".format(args.logdir))
            return 1
        compare(available, vae)
    else:
        evaluate(args.world_model, vae)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
