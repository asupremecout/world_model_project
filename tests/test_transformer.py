""" Tests for the Transformer dynamics model """
import unittest

import torch

from models.transformer_dynamics import (
    TransformerDynamics, TransformerDynamicsCell, mixture_mean)

LATENTS, ACTIONS, SUMMARY, SEQ = 32, 3, 256, 8


def build_model(dropout=0.):
    """ Small Transformer dynamics model for the tests """
    return TransformerDynamics(
        LATENTS, ACTIONS, SUMMARY, SEQ, d_model=64, n_heads=4, n_layers=2,
        d_ff=128, dropout=dropout, gaussians=5)


class TestTransformerDynamics(unittest.TestCase):
    """ Transformer dynamics model """
    def test_output_shapes(self):
        """ Multi-step forward returns the shapes the training loss expects """
        model = build_model()
        actions = torch.randn(SEQ, 2, ACTIONS)
        latents = torch.randn(SEQ, 2, LATENTS)

        mus, sigmas, logpi, rs, ds, summaries, aux_mus = model(actions, latents)

        self.assertEqual(mus.shape, (SEQ, 2, 5, LATENTS))
        self.assertEqual(sigmas.shape, (SEQ, 2, 5, LATENTS))
        self.assertEqual(logpi.shape, (SEQ, 2, 5))
        self.assertEqual(rs.shape, (SEQ, 2))
        self.assertEqual(ds.shape, (SEQ, 2))
        self.assertEqual(summaries.shape, (SEQ, 2, SUMMARY))
        self.assertEqual(aux_mus.shape, (SEQ, 2, LATENTS))

    def test_sigmas_positive_and_logpi_normalised(self):
        """ The mixture parameters must be valid """
        model = build_model()
        mus, sigmas, logpi, _, _, _, _ = model(
            torch.randn(SEQ, 2, ACTIONS), torch.randn(SEQ, 2, LATENTS))

        self.assertTrue(bool((sigmas > 0).all()))
        self.assertTrue((sigmas < 10).all(), "softplus keeps sigmas bounded")
        probs = logpi.exp().sum(dim=-1)
        self.assertLess(float((probs - 1).abs().max()), 1e-5)

    def test_causal(self):
        """ Changing the last action must not change earlier predictions """
        model = build_model()
        actions = torch.randn(SEQ, 1, ACTIONS)
        latents = torch.randn(SEQ, 1, LATENTS)

        mus_a = model(actions, latents)[0]
        mutated = actions.clone()
        mutated[-1] += 10.
        mus_b = model(mutated, latents)[0]

        diff = (mus_b[:-1] - mus_a[:-1]).abs().max()
        self.assertLess(float(diff), 1e-5)
        self.assertGreater(float((mus_b[-1] - mus_a[-1]).abs().max()), 1e-6)

    def test_too_long_sequence_rejected(self):
        """ The context window is a hard limit of the positional embeddings """
        model = build_model()
        with self.assertRaises(ValueError):
            model(torch.randn(SEQ + 1, 1, ACTIONS),
                  torch.randn(SEQ + 1, 1, LATENTS))

    def test_config_roundtrip(self):
        """ from_config rebuilds an equivalent model """
        model = build_model()
        clone = TransformerDynamics.from_config(model.config())

        self.assertEqual(clone.config(), model.config())
        self.assertEqual([p.shape for p in clone.parameters()],
                         [p.shape for p in model.parameters()])
        clone.load_state_dict(model.state_dict())

        actions = torch.randn(SEQ, 1, ACTIONS)
        latents = torch.randn(SEQ, 1, LATENTS)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(actions, latents)[0],
                                           clone(actions, latents)[0]))

    def test_cell_matches_sequence_model(self):
        """ One-step mode equals the last step of a teacher-forced pass """
        model = build_model()
        model.eval()
        cell = TransformerDynamicsCell(model)

        actions = torch.randn(SEQ, 1, ACTIONS)
        latents = torch.randn(SEQ, 1, LATENTS)

        with torch.no_grad():
            mus_seq, _, logpi_seq, _, _, _, _ = model(actions, latents)

            hidden = cell.initial_state(1)
            for t in range(SEQ):
                mus, _, logpi, _, _, hidden = cell(actions[t], latents[t], hidden)

            self.assertTrue(torch.allclose(mus, mus_seq[-1], atol=1e-5))
            self.assertTrue(torch.allclose(logpi, logpi_seq[-1], atol=1e-5))

    def test_cell_window_is_bounded(self):
        """ The rolling window never grows past the context length """
        model = build_model()
        cell = TransformerDynamicsCell(model)
        hidden = cell.initial_state(1)

        for _ in range(SEQ + 5):
            _, _, _, _, _, hidden = cell(torch.randn(1, ACTIONS),
                                         torch.randn(1, LATENTS), hidden)

        _, (latent_hist, action_hist) = hidden
        self.assertEqual(latent_hist.shape[0], SEQ)
        self.assertEqual(action_hist.shape[0], SEQ)

    def test_mixture_mean(self):
        """ With a single Gaussian the mixture mean is that Gaussian's mean """
        muscles = torch.randn(4, 1, LATENTS)
        logpi = torch.zeros(4, 1)
        self.assertTrue(torch.allclose(mixture_mean(muscles, logpi),
                                       muscles[:, 0], atol=1e-6))


if __name__ == '__main__':
    unittest.main()
