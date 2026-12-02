""" Tests for eval_dynamics.rollout_errors (free running metric). """
import unittest

import torch
import torch.nn.functional as f

from eval_dynamics import rollout_errors

LATENTS, ACTIONS, SUMMARY, SEQ = 32, 3, 64, 8


class _GaussianPointDynamics(object):
    """ Minimal stand-in for LatentDynamics with a single Gaussian component.

    ``predict`` receives the call index and the latent it was fed and returns
    the latent to report. With one component of probability 1,
    ``LatentDynamics.predict_latent`` returns exactly that value, so the
    metric sees precisely what ``predict`` returned.
    """
    def __init__(self, predict):
        self.arch = 'fake'
        self.latents = LATENTS
        self.actions = ACTIONS
        self.summary_size = SUMMARY
        self.predict = predict
        self.calls = 0

    def initial_hidden(self, batch_size=1, device=None):
        return [torch.zeros(batch_size, SUMMARY)]

    def step(self, action, latent, hidden):
        out = self.predict(self.calls, latent)
        self.calls += 1
        mus = out.unsqueeze(1)
        logpi = torch.zeros(out.size(0), 1)
        return (mus, torch.ones_like(mus), logpi,
                torch.zeros(out.size(0)), torch.zeros(out.size(0)), hidden)


class TestRolloutErrors(unittest.TestCase):
    """ Free running multi-step metric """
    def test_target_alignment(self):
        """ errors[k] = mse(prediction_k, latent_next_obs[t_warm + k]) """
        latent_obs = torch.randn(2, SEQ, LATENTS)
        latent_next_obs = torch.randn(2, SEQ, LATENTS)
        action = torch.randn(2, SEQ, ACTIONS)

        dynamics = _GaussianPointDynamics(lambda i, z: z)
        errors = rollout_errors(dynamics, latent_obs, action,
                                latent_next_obs, horizon=3, warm=2)

        # With pred = the latent it was fed, step 0 compares latent_obs[:, 2]
        # against latent_next_obs[:, 2]; every later step re-feeds the same
        # latent, so it compares latent_obs[:, 2] against [:, 3], [:, 4].
        for k in range(3):
            expected = float(f.mse_loss(latent_obs[:, 2],
                                        latent_next_obs[:, 2 + k]))
            self.assertAlmostEqual(float(errors[k]), expected, places=6,
                                   msg='step {}'.format(k))

    def test_oracle_predictor_has_zero_error(self):
        """ An identity dynamics on a constant trajectory has zero error.

        ``latent_obs`` is constant in time, so a model that predicts
        ``next = z`` is exact at every horizon step. Any misalignment of the
        warm-up offset or of the target index would show up immediately.
        """
        constant = torch.randn(2, 1, LATENTS).expand(2, SEQ, LATENTS).clone()
        latent_obs = constant
        latent_next_obs = constant.clone()
        action = torch.randn(2, SEQ, ACTIONS)

        dynamics = _GaussianPointDynamics(lambda index, latent: latent)
        errors = rollout_errors(dynamics, latent_obs, action,
                                latent_next_obs, horizon=4, warm=2)

        self.assertEqual(errors.shape, (4,))
        self.assertLess(float(errors.max()), 1e-6)

    def test_error_is_averaged_over_batch(self):
        """ The returned error is the batch mean, not the last sample """
        latent_obs = torch.zeros(2, SEQ, LATENTS)
        latent_next_obs = torch.zeros(2, SEQ, LATENTS)
        latent_next_obs[1] = 2.  # sample 1 is wrong by a constant 2
        action = torch.zeros(2, SEQ, ACTIONS)

        dynamics = _GaussianPointDynamics(lambda i, z: z)
        errors = rollout_errors(dynamics, latent_obs, action,
                                latent_next_obs, horizon=1, warm=1)

        # Sample 0: error 0. Sample 1: mse(0, 2) = 4. Batch mean = 2.
        self.assertAlmostEqual(float(errors[0]), 2.0, places=6)

    def test_horizon_and_warmup_are_bounded(self):
        """ The metric never indexes past the available sequence """
        latent_obs = torch.randn(1, 5, LATENTS)
        latent_next_obs = torch.randn(1, 5, LATENTS)
        action = torch.randn(1, 5, ACTIONS)

        dynamics = _GaussianPointDynamics(lambda i, z: z)
        errors = rollout_errors(dynamics, latent_obs, action,
                                latent_next_obs, horizon=99, warm=2)

        self.assertEqual(errors.shape, (3,))
        self.assertTrue(bool(torch.isfinite(torch.tensor(errors)).all()))

    def test_free_running_feeds_back_own_prediction(self):
        """ From the second free running step, the input is the own output """
        latent_obs = torch.randn(1, SEQ, LATENTS)
        latent_next_obs = torch.randn(1, SEQ, LATENTS)
        action = torch.randn(1, SEQ, ACTIONS)

        fed = []

        def predict(index, latent):
            fed.append(float(latent.sum()))
            return latent + 1.

        dynamics = _GaussianPointDynamics(predict)
        rollout_errors(dynamics, latent_obs, action, latent_next_obs,
                       horizon=3, warm=2)

        # call 0,1 : warm-up on real latents (their outputs are discarded)
        # call 2   : real latent at t=warm
        # call 3,4 : previous prediction, i.e. (previous + 1)
        expected = float(latent_obs[0, 2].sum()) + LATENTS
        self.assertAlmostEqual(fed[3], expected, places=4)


if __name__ == '__main__':
    unittest.main()
