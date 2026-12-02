"""
Loading and driving the latent dynamics model, for both architectures.

The baseline stores the LSTM MDN-RNN in ``<logdir>/mdrnn/best.tar`` and the
Transformer dynamics model in ``<logdir>/mdrnn_transformer/best.tar``. Both
checkpoints are understood here, so the controller training, the dreaming
environment and the evaluation scripts do not need to know which architecture
produced the weights: they all talk to ``LatentDynamics``.

``LatentDynamics`` exposes the one-step interface of ``MDRNNCell``:

    hidden = wm.initial_hidden(batch_size=1, device=device)
    mus, sigmas, logpi, r, d, hidden = wm.step(action, latent, hidden)

For the LSTM, ``hidden`` is the usual ``[h, c]`` pair. For the Transformer,
``hidden[0]`` is a belief/summary vector of the same role (this is what the
controller consumes) and ``hidden[1]`` is the rolling window of past tokens.
Because ``hidden[0]`` exists in both cases, ``Controller`` works unchanged.
"""
from os.path import join, exists

import torch

from models.mdrnn import MDRNN, MDRNNCell
from models.transformer_dynamics import (
    TransformerDynamics, TransformerDynamicsCell, mixture_mean)

# Directory (inside a logdir) where each architecture keeps its weights.
WORLD_MODEL_DIRS = {
    'mdrnn': 'mdrnn',
    'transformer': 'mdrnn_transformer',
}

DEFAULT_WORLD_MODEL = 'mdrnn'


def world_model_dir(mdir, world_model=DEFAULT_WORLD_MODEL):
    """ Checkpoint directory of ``world_model`` inside the logdir ``mdir``. """
    if world_model not in WORLD_MODEL_DIRS:
        raise ValueError("unknown world model '{}', expected one of {}".format(
            world_model, sorted(WORLD_MODEL_DIRS)))
    return join(mdir, WORLD_MODEL_DIRS[world_model])


def world_model_file(mdir, world_model=DEFAULT_WORLD_MODEL):
    """ Path of the best checkpoint of ``world_model``. """
    return join(world_model_dir(mdir, world_model), 'best.tar')


def load_checkpoint(mdir, world_model=DEFAULT_WORLD_MODEL, device='cpu'):
    """ Load the raw checkpoint dictionary (no model instantiation). """
    fname = world_model_file(mdir, world_model)
    assert exists(fname), "No world model at {}...".format(fname)
    return torch.load(fname, map_location=device)


def world_model_dims(mdir, world_model=DEFAULT_WORLD_MODEL):
    """ (latents, summary_size) of a trained world model, without loading it.

    ``summary_size`` is the size of the vector the controller reads: the LSTM
    hidden size for the baseline and the belief vector size for the
    Transformer.
    """
    config = load_checkpoint(mdir, world_model, device='cpu').get('config', {})
    latents = config.get('latents', 32)
    summary_size = config.get('summary_size', config.get('hiddens', 256))
    return latents, summary_size


def controller_dir(mdir, world_model=DEFAULT_WORLD_MODEL):
    """ Where the controller trained against ``world_model`` is stored.

    The baseline keeps ``<logdir>/ctrl``; other architectures get their own
    directory so that experiments can coexist inside a single logdir.
    """
    if world_model == DEFAULT_WORLD_MODEL:
        return join(mdir, 'ctrl')
    return join(mdir, 'ctrl_' + world_model)


def checkpoint_summary_size(state):
    """ Belief vector size stored in (or implied by) a checkpoint. """
    return state.get('config', {}).get('summary_size', state.get('summary_size'))


class LatentDynamics(object):
    """ Architecture agnostic one-step latent dynamics model. """
    def __init__(self, state, device):
        self.device = device
        self.arch = state.get('arch', 'mdrnn')
        self.epoch = state.get('epoch')
        self.precision = state.get('precision')
        self.config = state.get('config', {})

        if self.arch == 'transformer':
            model = TransformerDynamics.from_config(self.config)
            model.load_state_dict(state['state_dict'])
            model.to(device).eval()
            self.module = model
            self.cell = TransformerDynamicsCell(model)
            self.latents = model.latents
            self.actions = model.actions
            self.summary_size = model.summary_size
            self._sequence_module = model
        elif self.arch == 'mdrnn':
            latents = self.config.get('latents', 32)
            actions = self.config.get('actions', 3)
            hiddens = self.config.get('hiddens', 256)
            gaussians = self.config.get('gaussians', 5)
            cell = MDRNNCell(latents, actions, hiddens, gaussians)
            # The multi-step MDRNN stores LSTM weights as *_l0; the cell wants
            # the un-suffixed names (this is what the baseline does).
            cell.load_state_dict(
                {k.strip('_l0'): v for k, v in state['state_dict'].items()})
            cell.to(device).eval()
            self.module = cell
            self.cell = cell
            self.latents = latents
            self.actions = actions
            self.summary_size = hiddens

            # The multi-step module shares weights with the cell but its state
            # dict uses the *_l0 names, so it is loaded separately. It only
            # enables the vectorised teacher forced metric; the cell replay
            # fallback gives the same numbers.
            self._sequence_module = None
            try:
                sequence_module = MDRNN(latents, actions, hiddens, gaussians)
                sequence_module.load_state_dict(state['state_dict'])
                sequence_module.to(device).eval()
                self._sequence_module = sequence_module
            except (RuntimeError, KeyError):
                pass
        else:
            raise ValueError("unknown architecture '{}'".format(self.arch))

    def initial_hidden(self, batch_size=1, device=None):
        """ Fresh recurrent state on the right device. """
        device = self.device if device is None else device
        if self.arch == 'transformer':
            return self.cell.initial_state(batch_size, device)
        return [torch.zeros(batch_size, self.summary_size, device=device)
                for _ in range(2)]

    def forward_sequence(self, actions, latents):
        """ Teacher forced prediction over a whole subsequence.

        :args actions: (SEQ_LEN, BSIZE, ASIZE) torch tensor
        :args latents: (SEQ_LEN, BSIZE, LSIZE) torch tensor

        :returns: mus, sigmas, logpi, rs, ds (time-major, as in the baseline)
        """
        if self.arch == 'transformer':
            mus, sigmas, logpi, rs, ds, _, _ = self.module(actions, latents)
            return mus, sigmas, logpi, rs, ds

        if self._sequence_module is not None:
            return self._sequence_module(actions, latents)

        # Fallback: replay the cell step by step. Produces the same numbers as
        # the vectorised LSTM, only slower.
        seq_len, bsize = actions.size(0), actions.size(1)
        hidden = self.initial_hidden(bsize, self.device)
        outs = []
        for t in range(seq_len):
            mus, sigmas, logpi, r, d, hidden = self.cell(
                actions[t], latents[t], hidden)
            outs.append((mus, sigmas, logpi, r, d))
        mus, sigmas, logpi, rs, ds = [
            torch.stack([o[i] for o in outs]) for i in range(5)]
        return mus, sigmas, logpi, rs, ds

    def step(self, action, latent, hidden):
        """ One step forward, same signature as ``MDRNNCell.forward``. """
        return self.cell(action, latent, hidden)

    @staticmethod
    def predict_latent(mus, logpi):
        """ Deterministic next latent (mixture mean). """
        return mixture_mean(mus, logpi)

    def __repr__(self):
        return ("<LatentDynamics {} {} latents={} summary={} epoch={} "
                "precision={}>".format(
                    self.arch, type(self.module).__name__, self.latents,
                    self.summary_size, self.epoch, self.precision))
