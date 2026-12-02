""" Transformer dynamics model training.

Same protocol as ``trainmdrnn.py``: the VAE is frozen, the latents are
computed on the fly and the loss is the MDN-RNN loss used by the baseline
(GMM negative log-likelihood of the next latent + terminality BCE, plus the
reward MSE when ``--include_reward`` is passed). The only difference is the
sequence model and one auxiliary term that keeps the belief vector fed to the
controller informative (see ``models/transformer_dynamics.py``).

Checkpoints are written to ``<logdir>/mdrnn_transformer/{best,checkpoint}.tar``
and contain ``arch``/``config``/``summary_size`` so that
``utils.world_model.LatentDynamics`` can rebuild the model without any extra
information.
"""
import argparse
from functools import partial
from os.path import join, exists
from os import makedirs

import numpy as np
import torch
import torch.nn.functional as f
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from data.loaders import RolloutSequenceDataset
from models.transformer_dynamics import TransformerDynamics
from models.vae import VAE
from models.mdrnn import gmm_loss
from utils.learning import EarlyStopping, ReduceLROnPlateau
from utils.misc import ASIZE, LSIZE, RSIZE, RED_SIZE, SIZE, save_checkpoint
from utils.world_model import world_model_dir

parser = argparse.ArgumentParser("Transformer dynamics training")
parser.add_argument('--logdir', type=str,
                    help="Where things are logged and models are loaded from.")
parser.add_argument('--noreload', action='store_true',
                    help="Do not reload if specified.")
parser.add_argument('--include_reward', action='store_true',
                    help="Add a reward modelisation term to the loss.")
parser.add_argument('--data', type=str, default='datasets/carracing',
                    help="Root of the rollout dataset.")
parser.add_argument('--bsize', type=int, default=16, help="Batch size.")
parser.add_argument('--seq-len', type=int, default=32,
                    help="Context length in timesteps (also the maximum "
                         "window used at inference).")
parser.add_argument('--min-crop-len', type=int, default=None,
                    help="If set, each batch is cropped to a random length in "
                         "[min_crop_len, seq_len]. Makes the model robust to "
                         "the variable window length seen at inference.")
parser.add_argument('--epochs', type=int, default=30, help="Number of epochs.")
parser.add_argument('--lr', type=float, default=1e-3, help="Learning rate.")
parser.add_argument('--num-workers', type=int, default=8,
                    help="DataLoader worker processes.")
parser.add_argument('--d-model', type=int, default=192,
                    help="Transformer width.")
parser.add_argument('--n-heads', type=int, default=4,
                    help="Attention heads (must divide d_model).")
parser.add_argument('--n-layers', type=int, default=2,
                    help="Number of Transformer blocks.")
parser.add_argument('--d-ff', type=int, default=None,
                    help="MLP width inside the blocks (default 4 * d_model).")
parser.add_argument('--dropout', type=float, default=0.1, help="Dropout rate.")
parser.add_argument('--gaussians', type=int, default=5,
                    help="Number of Gaussian mixture components.")
parser.add_argument('--aux-weight', type=float, default=0.1,
                    help="Weight of the auxiliary next-latent regression on "
                         "the belief vector fed to the controller.")
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BSIZE = args.bsize
SEQ_LEN = args.seq_len
epochs = args.epochs

# Loading VAE (frozen)
vae_file = join(args.logdir, 'vae', 'best.tar')
assert exists(vae_file), "No trained VAE in the logdir..."
state = torch.load(vae_file)
print("Loading VAE at epoch {} "
      "with test error {}".format(
          state['epoch'], state['precision']))

vae = VAE(3, LSIZE).to(device)
vae.load_state_dict(state['state_dict'])
vae.eval()
for param in vae.parameters():
    param.requires_grad_(False)

# Loading model
rnn_dir = world_model_dir(args.logdir, 'transformer')
rnn_file = join(rnn_dir, 'best.tar')

if not exists(rnn_dir):
    makedirs(rnn_dir, exist_ok=True)

model = TransformerDynamics(
    latents=LSIZE, actions=ASIZE, summary_size=RSIZE,
    seq_len=SEQ_LEN, d_model=args.d_model, n_heads=args.n_heads,
    n_layers=args.n_layers, d_ff=args.d_ff, dropout=args.dropout,
    gaussians=args.gaussians).to(device)
optimizer = torch.optim.RMSprop(model.parameters(), lr=args.lr, alpha=.9)
scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=5)
earlystopping = EarlyStopping('min', patience=30)


if exists(rnn_file) and not args.noreload:
    rnn_state = torch.load(rnn_file)
    print("Loading Transformer dynamics at epoch {} "
          "with test error {}".format(
              rnn_state["epoch"], rnn_state["precision"]))
    model.load_state_dict(rnn_state["state_dict"])
    optimizer.load_state_dict(rnn_state["optimizer"])
    scheduler.load_state_dict(rnn_state["scheduler"])
    earlystopping.load_state_dict(rnn_state["earlystopping"])


# Data Loading
transform = transforms.Lambda(
    lambda x: np.transpose(x, (0, 3, 1, 2)) / 255)
train_loader = DataLoader(
    RolloutSequenceDataset(args.data, SEQ_LEN, transform, buffer_size=30),
    batch_size=BSIZE, num_workers=args.num_workers, shuffle=True)
test_loader = DataLoader(
    RolloutSequenceDataset(args.data, SEQ_LEN, transform, train=False, buffer_size=10),
    batch_size=BSIZE, num_workers=args.num_workers)

def to_latent(obs, next_obs):
    """ Transform observations to latent space.

    :args obs: 5D torch tensor (BSIZE, SEQ_LEN, 3, SIZE, SIZE)
    :args next_obs: 5D torch tensor (BSIZE, SEQ_LEN, 3, SIZE, SIZE)

    :returns: (latent_obs, latent_next_obs)
        - latent_obs: 4D torch tensor (BSIZE, SEQ_LEN, LSIZE)
        - next_latent_obs: 4D torch tensor (BSIZE, SEQ_LEN, LSIZE)
    """
    bsize, seq_len = obs.size(0), obs.size(1)
    with torch.no_grad():
        obs, next_obs = [
            f.interpolate(x.reshape(-1, 3, SIZE, SIZE), size=RED_SIZE,
                          mode='bilinear', align_corners=True)
            for x in (obs, next_obs)]

        (obs_mu, obs_logsigma), (next_obs_mu, next_obs_logsigma) = [
            vae(x)[1:] for x in (obs, next_obs)]

        latent_obs, latent_next_obs = [
            (x_mu + x_logsigma.exp() * torch.randn_like(x_mu)).view(
                bsize, seq_len, LSIZE)
            for x_mu, x_logsigma in
            [(obs_mu, obs_logsigma), (next_obs_mu, next_obs_logsigma)]]
    return latent_obs, latent_next_obs

def get_loss(latent_obs, action, reward, terminal,
             latent_next_obs, include_reward: bool):
    """ Compute losses.

    The loss that is computed is:
    (GMMLoss(latent_next_obs, GMMPredicted) + MSE(reward, predicted_reward) +
         BCE(terminal, logit_terminal)) / (LSIZE + 2)
    plus ``aux_weight * MSE(latent_next_obs, aux_predicted)``.

    :args latent_obs: (BSIZE, SEQ_LEN, LSIZE) torch tensor
    :args action: (BSIZE, SEQ_LEN, ASIZE) torch tensor
    :args reward: (BSIZE, SEQ_LEN) torch tensor
    :args latent_next_obs: (BSIZE, SEQ_LEN, LSIZE) torch tensor

    :returns: dictionary of losses, containing the gmm, the mse, the bce, the
        auxiliary term and the averaged loss.
    """
    latent_obs, action,\
        reward, terminal,\
        latent_next_obs = [arr.transpose(1, 0)
                           for arr in [latent_obs, action,
                                       reward, terminal,
                                       latent_next_obs]]
    mus, sigmas, logpi, rs, ds, _, aux_mus = model(action, latent_obs)
    gmm = gmm_loss(latent_next_obs, mus, sigmas, logpi)
    bce = f.binary_cross_entropy_with_logits(ds, terminal)
    aux = f.mse_loss(aux_mus, latent_next_obs)
    if include_reward:
        mse = f.mse_loss(rs, reward)
        scale = LSIZE + 2
    else:
        mse = 0
        scale = LSIZE + 1
    loss = (gmm + bce + mse) / scale + args.aux_weight * aux
    return dict(gmm=gmm, bce=bce, mse=mse, aux=aux, loss=loss)


def data_pass(epoch, train, include_reward): # pylint: disable=too-many-locals
    """ One pass through the data """
    if train:
        model.train()
        loader = train_loader
    else:
        model.eval()
        loader = test_loader

    loader.dataset.load_next_buffer()

    cum_loss = 0
    cum_gmm = 0
    cum_bce = 0
    cum_mse = 0
    cum_aux = 0

    pbar = tqdm(total=len(loader.dataset), desc="Epoch {}".format(epoch))
    for i, data in enumerate(loader):
        obs, action, reward, terminal, next_obs = [arr.to(device) for arr in data]

        # transform obs
        latent_obs, latent_next_obs = to_latent(obs, next_obs)

        # Optional sequence cropping: the model must work for every window
        # length up to SEQ_LEN because inference starts from an empty window.
        if train and args.min_crop_len:
            crop_len = np.random.randint(
                max(1, min(args.min_crop_len, SEQ_LEN)), SEQ_LEN + 1)
            if crop_len < latent_obs.size(1):
                latent_obs = latent_obs[:, -crop_len:]
                latent_next_obs = latent_next_obs[:, -crop_len:]
                action = action[:, -crop_len:]
                reward = reward[:, -crop_len:]
                terminal = terminal[:, -crop_len:]

        if train:
            losses = get_loss(latent_obs, action, reward,
                              terminal, latent_next_obs, include_reward)

            optimizer.zero_grad()
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        else:
            with torch.no_grad():
                losses = get_loss(latent_obs, action, reward,
                                  terminal, latent_next_obs, include_reward)

        cum_loss += losses['loss'].item()
        cum_gmm += losses['gmm'].item()
        cum_bce += losses['bce'].item()
        cum_aux += losses['aux'].item()
        cum_mse += losses['mse'].item() if hasattr(losses['mse'], 'item') else \
            losses['mse']

        pbar.set_postfix_str("loss={loss:10.6f} bce={bce:10.6f} "
                             "gmm={gmm:10.6f} aux={aux:10.6f}".format(
                                 loss=cum_loss / (i + 1), bce=cum_bce / (i + 1),
                                 gmm=cum_gmm / LSIZE / (i + 1),
                                 aux=cum_aux / (i + 1)))
        pbar.update(obs.size(0))
    pbar.close()
    return cum_loss * BSIZE / len(loader.dataset)


train = partial(data_pass, train=True, include_reward=args.include_reward)
test = partial(data_pass, train=False, include_reward=args.include_reward)

cur_best = None
for e in range(epochs):
    train(e)
    test_loss = test(e)
    scheduler.step(test_loss)
    earlystopping.step(test_loss)

    is_best = not cur_best or test_loss < cur_best
    if is_best:
        cur_best = test_loss
    checkpoint_fname = join(rnn_dir, 'checkpoint.tar')
    save_checkpoint({
        "arch": "transformer",
        "config": model.config(),
        "summary_size": model.summary_size,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'earlystopping': earlystopping.state_dict(),
        "precision": test_loss,
        "epoch": e}, is_best, checkpoint_fname,
                    rnn_file)

    if earlystopping.stop:
        print("End of Training because of early stopping at epoch {}".format(e))
        break
