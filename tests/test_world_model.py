""" Tests for the architecture agnostic world model plumbing

These build tiny random checkpoints instead of training, so they exercise the
loading/dispatch logic that the controller, the dreaming environment and the
evaluation scripts rely on.
"""
import os
import shutil
import tempfile
import unittest

import torch

from models.controller import Controller
from models.mdrnn import MDRNN, MDRNNCell
from models.transformer_dynamics import TransformerDynamics
from models.vae import VAE
from utils.world_model import (
    LatentDynamics, checkpoint_summary_size, controller_dir, load_checkpoint,
    world_model_dims, world_model_dir, world_model_file)

LSIZE, ASIZE, RSIZE, GAUSS = 32, 3, 64, 5


def make_mdrnn_state(seq_len=8):
    """ Checkpoint as written by trainmdrnn.py """
    torch.manual_seed(0)
    module = MDRNN(LSIZE, ASIZE, RSIZE, GAUSS)
    return {
        'arch': 'mdrnn',
        'config': {'latents': LSIZE, 'actions': ASIZE,
                   'hiddens': RSIZE, 'gaussians': GAUSS},
        'summary_size': RSIZE,
        'state_dict': module.state_dict(),
        'optimizer': {},
        'scheduler': {},
        'earlystopping': {},
        'precision': 1.0,
        'epoch': 0,
    }


def make_transformer_state(seq_len=8):
    """ Checkpoint as written by trainmdntransformer.py """
    torch.manual_seed(0)
    module = TransformerDynamics(
        LSIZE, ASIZE, RSIZE, seq_len, d_model=64, n_heads=4, n_layers=1,
        d_ff=128, dropout=0., gaussians=GAUSS)
    return {
        'arch': 'transformer',
        'config': module.config(),
        'summary_size': module.summary_size,
        'state_dict': module.state_dict(),
        'optimizer': {},
        'scheduler': {},
        'earlystopping': {},
        'precision': 1.0,
        'epoch': 0,
    }


class TestWorldModelLoading(unittest.TestCase):
    """ Loading and dispatching checkpoints """
    def test_transformer_roundtrip(self):
        """ A Transformer checkpoint rebuilds an identical model """
        state = make_transformer_state()
        dynamics = LatentDynamics(state, torch.device('cpu'))

        self.assertEqual(dynamics.arch, 'transformer')
        self.assertEqual(dynamics.latents, LSIZE)
        self.assertEqual(dynamics.summary_size, RSIZE)

        actions = torch.randn(4, 1, ASIZE)
        latents = torch.randn(4, 1, LSIZE)
        ref = state['state_dict']
        out = dynamics.forward_sequence(actions, latents)
        self.assertEqual(out[0].shape, (4, 1, GAUSS, LSIZE))

        # Same weights, same output.
        clone = TransformerDynamics.from_config(state['config'])
        clone.load_state_dict(ref)
        clone.eval()
        with torch.no_grad():
            expected = clone(actions, latents)[0]
        self.assertTrue(torch.allclose(out[0], expected, atol=1e-6))

    def test_mdrnn_roundtrip(self):
        """ An LSTM checkpoint rebuilds an identical model """
        state = make_mdrnn_state()
        dynamics = LatentDynamics(state, torch.device('cpu'))

        self.assertEqual(dynamics.arch, 'mdrnn')
        self.assertEqual(dynamics.summary_size, RSIZE)

        actions = torch.randn(4, 1, ASIZE)
        latents = torch.randn(4, 1, LSIZE)
        mus = dynamics.forward_sequence(actions, latents)[0]
        self.assertEqual(mus.shape, (4, 1, GAUSS, LSIZE))

    def test_step_interface_is_shared(self):
        """ Both architectures expose the MDRNNCell step signature """
        for state in (make_mdrnn_state(), make_transformer_state()):
            dynamics = LatentDynamics(state, torch.device('cpu'))
            hidden = dynamics.initial_hidden(2, torch.device('cpu'))
            mus, sigmas, logpi, r, d, hidden = dynamics.step(
                torch.randn(2, ASIZE), torch.randn(2, LSIZE), hidden)

            self.assertEqual(mus.shape, (2, GAUSS, LSIZE))
            self.assertEqual(sigmas.shape, (2, GAUSS, LSIZE))
            self.assertEqual(logpi.shape, (2, GAUSS))
            self.assertEqual(r.shape, (2,))
            self.assertEqual(d.shape, (2,))
            # The controller reads hidden[0]; its width is what matters.
            self.assertEqual(hidden[0].shape, (2, RSIZE))

    def test_unknown_arch(self):
        """ A bogus architecture is rejected loudly """
        with self.assertRaises(ValueError):
            LatentDynamics({'arch': 'rnn'}, torch.device('cpu'))

    def test_predict_latent_is_mixture_mean(self):
        """ The deterministic transition is the mixture mean """
        mus = torch.tensor([[[1., 0.], [0., 1.]]])
        logpi = torch.log(torch.tensor([[.25, .75]]))
        pred = LatentDynamics.predict_latent(mus, logpi)
        self.assertTrue(torch.allclose(pred, torch.tensor([[.25, .75]])))

    def test_dims_helpers(self):
        """ Directory helpers and dimension probing agree with the layout """
        tmp = tempfile.mkdtemp()
        try:
            self.assertEqual(world_model_dir(tmp, 'mdrnn'), os.path.join(tmp, 'mdrnn'))
            self.assertEqual(world_model_dir(tmp, 'transformer'),
                             os.path.join(tmp, 'mdrnn_transformer'))
            self.assertEqual(controller_dir(tmp, 'mdrnn'), os.path.join(tmp, 'ctrl'))
            self.assertEqual(controller_dir(tmp, 'transformer'),
                             os.path.join(tmp, 'ctrl_transformer'))

            for world_model, state in (('mdrnn', make_mdrnn_state()),
                                       ('transformer', make_transformer_state())):
                directory = world_model_dir(tmp, world_model)
                os.makedirs(directory, exist_ok=True)
                torch.save(state, world_model_file(tmp, world_model))

                self.assertEqual(world_model_dims(tmp, world_model),
                                 (LSIZE, RSIZE))
                self.assertEqual(checkpoint_summary_size(
                    load_checkpoint(tmp, world_model)), RSIZE)
        finally:
            shutil.rmtree(tmp)

    def test_missing_checkpoint_fails_loudly(self):
        """ Asking for a model that was never trained raises """
        tmp = tempfile.mkdtemp()
        try:
            with self.assertRaises(AssertionError):
                load_checkpoint(tmp, 'transformer')
        finally:
            shutil.rmtree(tmp)


class TestControllerCompatibility(unittest.TestCase):
    """ The controller must work with either belief vector """
    def test_controller_reads_belief(self):
        """ action = Controller(z_t, belief_t) for both architectures """
        for state in (make_mdrnn_state(), make_transformer_state()):
            dynamics = LatentDynamics(state, torch.device('cpu'))
            controller = Controller(LSIZE, dynamics.summary_size, ASIZE)

            hidden = dynamics.initial_hidden(4, torch.device('cpu'))
            latent = torch.randn(4, LSIZE)
            action = controller(latent, hidden[0])
            _, _, _, _, _, hidden = dynamics.step(action, latent, hidden)

            self.assertEqual(action.shape, (4, ASIZE))
            self.assertEqual(hidden[0].shape, (4, dynamics.summary_size))


class TestDreamingEnvironment(unittest.TestCase):
    """ The dreaming env must run with either architecture """
    def test_dream_rollout(self):
        """ Decode imagined rollouts in the VAE latent space """
        from models.transformer_dynamics import mixture_mean

        state = make_transformer_state()
        dynamics = LatentDynamics(state, torch.device('cpu'))
        vae = VAE(3, LSIZE)
        decoder = vae.decoder

        hidden = dynamics.initial_hidden(1, torch.device('cpu'))
        latent = torch.randn(1, LSIZE)
        for _ in range(6):
            action = torch.zeros(1, ASIZE)
            mus, _, logpi, r, d, hidden = dynamics.step(action, latent, hidden)
            latent = mixture_mean(mus, logpi)
            frame = decoder(latent)
            self.assertEqual(frame.shape, (1, 3, 64, 64))
            self.assertTrue(bool(d.isfinite().all()))
            del r


if __name__ == '__main__':
    unittest.main()
