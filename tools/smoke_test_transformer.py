""" End to end smoke test of the Transformer world model pipeline.

Builds a tiny synthetic dataset and a randomly initialised VAE, then runs one
epoch of ``trainmdrnn.py`` (baseline LSTM), one epoch of
``trainmdntransformer.py`` and ``eval_dynamics.py --compare``. The point is not
to learn anything useful (there is no real data) but to prove that data
loading, VAE encoding, the loss, checkpoint writing, architecture detection and
the evaluation script all agree with each other.

Run from the baseline directory:
    python tools/smoke_test_transformer.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from models.vae import VAE # pylint: disable=wrong-import-position
from utils.misc import LSIZE # pylint: disable=wrong-import-position

ROLLOUTS = 6
ROLLOUT_LEN = 96


def make_dataset(root):
    """ Tiny CarRacing-like dataset: 6 rollouts in 3 thread directories. """
    rng = np.random.RandomState(0)
    for i in range(ROLLOUTS):
        thread = os.path.join(root, 'thread_{}'.format(i % 3))
        os.makedirs(thread, exist_ok=True)
        np.savez(
            os.path.join(thread, 'rollout_{}.npz'.format(i)),
            observations=rng.randint(0, 256, (ROLLOUT_LEN, 64, 64, 3),
                                     dtype=np.uint8),
            rewards=rng.randn(ROLLOUT_LEN).astype(np.float32),
            actions=rng.uniform(-1, 1, (ROLLOUT_LEN, 3)).astype(np.float32),
            terminals=np.zeros(ROLLOUT_LEN, dtype=bool))


def make_vae(logdir):
    """ Untrained VAE checkpoint, enough to exercise the frozen encoder path. """
    os.makedirs(os.path.join(logdir, 'vae'), exist_ok=True)
    vae = VAE(3, LSIZE)
    torch.save({'epoch': 0, 'precision': 0., 'state_dict': vae.state_dict(),
                'optimizer': {}, 'scheduler': {}, 'earlystopping': {}},
               os.path.join(logdir, 'vae', 'best.tar'))


def run(cmd, env):
    """ Run a subprocess, echo the tail of its output, return the exit code. """
    print('\n$ ' + ' '.join(os.path.basename(c) if i == 0 else c
                            for i, c in enumerate(cmd)))
    proc = subprocess.run(cmd, cwd=HERE, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          check=False)
    tail = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    print('\n'.join(tail[-30:]))
    return proc.returncode


def main():
    """ Build the fixture, run the scripts, clean up. """
    tmp = tempfile.mkdtemp(prefix='wm_smoke_')
    try:
        data_root = os.path.join(tmp, 'carracing')
        logdir = os.path.join(tmp, 'exp')
        make_dataset(data_root)
        make_vae(logdir)
        print('dataset: {}  logdir: {}'.format(data_root, logdir))

        env = dict(os.environ)
        env['PYTHONPATH'] = HERE
        env['SDL_VIDEODRIVER'] = 'dummy'
        py = sys.executable

        codes = {}
        codes['baseline LSTM'] = run(
            [py, 'trainmdrnn.py', '--logdir', logdir, '--data', data_root,
             '--bsize', '2', '--seq-len', '16', '--num-workers', '0',
             '--epochs', '1', '--noreload'], env)
        codes['transformer'] = run(
            [py, 'trainmdntransformer.py', '--logdir', logdir,
             '--data', data_root, '--bsize', '2', '--seq-len', '16',
             '--num-workers', '0', '--epochs', '1', '--min-crop-len', '4',
             '--d-model', '64', '--n-heads', '4', '--n-layers', '1',
             '--noreload'], env)
        codes['eval --compare'] = run(
            [py, 'eval_dynamics.py', '--logdir', logdir, '--data', data_root,
             '--seq-len', '16', '--horizon', '8', '--bsize', '2',
             '--n-batches', '2', '--compare'], env)

        print('\n=== exit codes ===')
        for step, code in codes.items():
            print('  {:18s} {}'.format(step, code))

        ok = all(code == 0 for code in codes.values())
        print('\nSMOKE TEST {}'.format('PASSED' if ok else 'FAILED'))
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
