# world_model_project

Reimplementation of *World Models* (Ha & Schmidhuber, 2018) on CarRacing-v0, plus a
causal-Transformer variant of the latent dynamics model that can be swapped in
without touching the controller.

Three parts:

* **V** — a VAE that compresses 64×64×3 frames into a 32-dim latent state.
* **M** — the latent dynamics model. Two implementations behind one interface:
  the LSTM + mixture-density RNN of the original paper (`mdrnn`), and a causal
  Transformer with a learned belief vector (`transformer`).
* **C** — a linear controller, trained with CMA-ES in the real environment.

## Layout

```
models/
  vae.py                  V: encoder / decoder
  mdrnn.py                M (baseline): LSTM + Gaussian mixture, plus gmm_loss
  transformer_dynamics.py M (variant): causal Transformer, belief vector, aux head
  controller.py           C: linear policy mapping [z_t; h_t] to actions
utils/
  misc.py                 env patching, transforms, RolloutGenerator, param (de)serialisation
  world_model.py          LatentDynamics: architecture-agnostic one-step dynamics
  learning.py             early stopping and LR scheduling
data/
  carracing.py            data collection (random / brownian policy)
  loaders.py              episode -> (obs, action, reward, terminal, next_obs) windows
trainvae.py               train V
trainmdrnn.py             train M (LSTM)
trainmdntransformer.py    train M (Transformer)
traincontroller.py        train C with CMA-ES, --world-model selects M
eval_dynamics.py          one-step / multi-step latent prediction error
eval_transfer.py          controller returns in the real environment
tests/                    unit tests (data, env, gmm, transformer, world model, eval)
tools/                    smoke test for the Transformer dynamics model
docs/                     notes on training scale
```

Both dynamics models are stored as `<logdir>/mdrnn/best.tar` and
`<logdir>/mdrnn_transformer/best.tar`; controllers are stored as
`<logdir>/ctrl/best.tar` and `<logdir>/ctrl_transformer/best.tar`. Every
checkpoint carries its own `arch`/`config`, so a model can be rebuilt without
hardcoding any dimension.

## Install

Python 3.9 is what this was developed on. `gym==0.21.0` predates the current
packaging metadata and needs an older pip:

```bash
pip install "pip==23.3.2" "setuptools==59.5.0"
pip install --no-build-isolation --no-deps "gym==0.21.0"
pip install -r requirements.txt
```

On Windows keep `--num-workers 0` for the training scripts (the `spawn` start
method re-imports the main module and the loader deadlocks).

## Run

```bash
# data
python -m data.carracing --dir datasets/carracing/thread_1 --rollouts 94 --policy brown

# V
python trainvae.py --logdir exp1

# M, either architecture
python trainmdrnn.py          --logdir exp1
python trainmdntransformer.py --logdir exp1 --aux-weight 0.1

# C, against the selected M
python traincontroller.py --logdir exp1 --world-model mdrnn \
    --pop-size 32 --n-samples 8 --max-workers 16 --target-return 700
python traincontroller.py --logdir exp1 --world-model transformer \
    --pop-size 32 --n-samples 8 --max-workers 16 --target-return 700

# evaluation
python eval_dynamics.py --logdir exp1 --world-model transformer --horizon 32
python eval_transfer.py --logdir exp1 --world-model transformer \
    --n 20 --seed 0 --out exp1/eval/transformer_seed0.json
```

`--target-return` is the CMA-ES stop criterion, so the reported return is the
value reached at that threshold, not the ceiling of the controller.

## Notes

* `eval_transfer.py` fixes the track schedule with `seed + k`, so track `k` is
  the same track for every architecture; numbers from different `--seed` values
  are not comparable.
* The Transformer additionally trains a 256-dim belief vector with an auxiliary
  next-latent loss (`--aux-weight`, default 0.1). It is not a pure architecture
  swap: the auxiliary objective is part of the model being compared.
