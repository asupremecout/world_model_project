"""
Simulated carracing environment.
"""
import argparse
from os.path import join, exists
import torch
from torch.distributions.categorical import Categorical
import gym
from gym import spaces
from models.vae import VAE
from models.transformer_dynamics import mixture_mean
from utils.world_model import LatentDynamics, load_checkpoint
from utils.misc import LSIZE, RED_SIZE

import numpy as np

class SimulatedCarracing(gym.Env): # pylint: disable=too-many-instance-attributes
    """
    Simulated Car Racing.

    Gym environment using learnt VAE and latent dynamics model to simulate the
    CarRacing-v0 environment.

    :args directory: directory from which the vae and world model are
        loaded.
    :args world_model: 'mdrnn' (baseline LSTM) or 'transformer'
    """
    def __init__(self, directory, world_model='mdrnn'):
        vae_file = join(directory, 'vae', 'best.tar')
        assert exists(vae_file), "No VAE model in the directory..."

        # spaces
        self.action_space = spaces.Box(np.array([-1, 0, 0]), np.array([1, 1, 1]))
        self.observation_space = spaces.Box(low=0, high=255, shape=(RED_SIZE, RED_SIZE, 3),
                                            dtype=np.uint8)

        # load VAE
        vae = VAE(3, LSIZE)
        vae_state = torch.load(vae_file, map_location=lambda storage, location: storage)
        print("Loading VAE at epoch {}, "
              "with test error {}...".format(
                  vae_state['epoch'], vae_state['precision']))
        vae.load_state_dict(vae_state['state_dict'])
        self._decoder = vae.decoder

        # load latent dynamics model (LSTM or Transformer)
        rnn_state = load_checkpoint(directory, world_model,
                                    device=torch.device('cpu'))
        print("Loading {} world model at epoch {}, "
              "with test error {}...".format(
                  world_model, rnn_state['epoch'], rnn_state['precision']))
        self.world_model = world_model
        self._dynamics = LatentDynamics(rnn_state, torch.device('cpu'))
        self._rnn = self._dynamics.cell

        # init state
        self._lstate = torch.randn(1, LSIZE)
        self._hstate = self._dynamics.initial_hidden(1, torch.device('cpu'))

        # obs
        self._obs = None
        self._visual_obs = None

        # rendering
        self.monitor = None
        self.figure = None

    def reset(self):
        """ Resetting """
        import matplotlib.pyplot as plt
        self._lstate = torch.randn(1, LSIZE)
        self._hstate = self._dynamics.initial_hidden(1, torch.device('cpu'))

        # also reset monitor
        if not self.monitor:
            self.figure = plt.figure()
            self.monitor = plt.imshow(
                np.zeros((RED_SIZE, RED_SIZE, 3),
                         dtype=np.uint8))

    def step(self, action):
        """ One step forward """
        with torch.no_grad():
            action = torch.Tensor(action).unsqueeze(0)
            mu, sigma, pi, r, d, n_h = self._rnn(action, self._lstate, self._hstate)
            self._hstate = n_h

            if self.world_model == 'transformer':
                # Deterministic mixture mean, which is the natural analogue of
                # picking a component in the LSTM baseline but has no sampling
                # noise: dream rollouts stay comparable across architectures.
                self._lstate = mixture_mean(mu, pi)
            else:
                pi = pi.squeeze()
                mixt = Categorical(torch.exp(pi)).sample().item()
                self._lstate = mu[:, mixt, :]

            self._obs = self._decoder(self._lstate)
            np_obs = self._obs.numpy()
            np_obs = np.clip(np_obs, 0, 1) * 255
            np_obs = np.transpose(np_obs, (0, 2, 3, 1))
            np_obs = np_obs.squeeze()
            np_obs = np_obs.astype(np.uint8)
            self._visual_obs = np_obs

            return np_obs, r.item(), d.item() > 0

    def render(self): # pylint: disable=arguments-differ
        """ Rendering """
        import matplotlib.pyplot as plt
        if not self.monitor:
            self.figure = plt.figure()
            self.monitor = plt.imshow(
                np.zeros((RED_SIZE, RED_SIZE, 3),
                         dtype=np.uint8))
        self.monitor.set_data(self._visual_obs)
        plt.pause(.01)

if __name__ == '__main__':
    # argument parsing
    parser = argparse.ArgumentParser()
    parser.add_argument('--logdir', type=str, help='Directory from which the world model and '
                        'VAE are retrieved.')
    parser.add_argument('--world-model', type=str, default='mdrnn',
                        choices=['mdrnn', 'transformer'],
                        help='Which latent dynamics model to load.')
    args = parser.parse_args()
    env = SimulatedCarracing(args.logdir, args.world_model)

    env.reset()
    action = np.array([0., 0., 0.])

    def on_key_press(event):
        """ Defines key pressed behavior """
        if event.key == 'up':
            action[1] = 1
        if event.key == 'down':
            action[2] = .8
        if event.key == 'left':
            action[0] = -1
        if event.key == 'right':
            action[0] = 1

    def on_key_release(event):
        """ Defines key pressed behavior """
        if event.key == 'up':
            action[1] = 0
        if event.key == 'down':
            action[2] = 0
        if event.key == 'left' and action[0] == -1:
            action[0] = 0
        if event.key == 'right' and action[0] == 1:
            action[0] = 0

    env.figure.canvas.mpl_connect('key_press_event', on_key_press)
    env.figure.canvas.mpl_connect('key_release_event', on_key_release)
    while True:
        _, _, done = env.step(action)
        env.render()
        if done:
            break
