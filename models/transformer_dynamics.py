"""
Transformer dynamics model for the latent world model.

This module is a drop-in replacement for the LSTM Mixture-Density RNN
(``models/mdrnn.py``). It keeps the same inputs (current latent + action),
the same outputs (GMM parameters of the next latent, reward, terminality) and
therefore the same loss (``gmm_loss``), so a comparison between the LSTM and
the Transformer only depends on the sequence model itself.

Two front-ends share one set of weights:

* sequence mode -> ``TransformerDynamics.forward(actions, latents)``
  Teacher forced prediction over a whole subsequence. Used for training.

* one-step mode -> ``TransformerDynamicsCell.forward(action, latent, hidden)``
  Used by the controller / dream rollouts. It keeps a sliding window of the
  last ``seq_len`` (latent, action) tokens, so the relative positional
  embeddings seen at inference match the ones seen during training.

The one-step mode re-runs the (causal) transformer on the rolling window
instead of caching keys/values: with ``seq_len = 32`` and a small model this
costs a fraction of the VAE forward pass and removes any risk of a stale or
misaligned KV cache. Because the attention mask is causal, the window only
lets the model look at the past, which is what makes this a dynamics model.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as f

_CONFIG_KEYS = ('latents', 'actions', 'summary_size', 'seq_len', 'd_model',
                'n_heads', 'n_layers', 'd_ff', 'dropout', 'gaussians')


class CausalSelfAttention(nn.Module):
    """ Multi-head causal self-attention.

    Implemented by hand (instead of ``nn.MultiheadAttention``) so that the
    masking is explicit and so that the module runs on the older PyTorch
    versions supported by this repository.
    """
    def __init__(self, d_model, n_heads, max_len, dropout):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model ({}) must be divisible by n_heads ({})"
                             .format(d_model, n_heads))
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Lower triangular boolean mask, kept out of the state dict.
        mask = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
        self.register_buffer('mask', mask.view(1, 1, max_len, max_len),
                             persistent=False)

    def forward(self, x):
        bsize, tlen, d_model = x.size()

        q, k, v = self.qkv(x).split(d_model, dim=2)
        shape = (bsize, tlen, self.n_heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)

        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # -1e9 instead of -inf: keeps softmax finite even in odd corner cases.
        att = att.masked_fill(self.mask[:, :, :tlen, :tlen].logical_not(), -1e9)
        att = self.attn_dropout(f.softmax(att, dim=-1))

        out = torch.matmul(att, v)
        out = out.transpose(1, 2).contiguous().view(bsize, tlen, d_model)
        return self.resid_dropout(self.proj(out))


class TransformerBlock(nn.Module):
    """ Pre-LayerNorm Transformer block (attention + MLP residual paths). """
    def __init__(self, d_model, n_heads, d_ff, max_len, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TransformerDynamics(nn.Module):
    """ Causal Transformer mapping (latent, action) tokens to next-latent GMMs.

    At each timestep t the model receives the token ``[z_t, a_t]`` and predicts
    ``z_{t+1}`` (with a Gaussian mixture), the reward ``r_t`` and the terminal
    logit ``d_t``, exactly like the MDN-RNN baseline.

    It additionally emits a ``summary_size`` belief vector, which plays the
    role of the LSTM hidden state for the (linear) controller. That vector is
    trained with an auxiliary one-step latent prediction loss so that it is
    informative instead of being a random projection of the features.
    """
    def __init__(self, latents, actions, summary_size, seq_len, # pylint: disable=too-many-arguments
                 d_model=192, n_heads=4, n_layers=2, d_ff=None,
                 dropout=0.1, gaussians=5):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model ({}) must be divisible by n_heads ({})"
                             .format(d_model, n_heads))

        self.latents = latents
        self.actions = actions
        self.summary_size = summary_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff if d_ff is not None else 4 * d_model
        self.dropout = dropout
        self.gaussians = gaussians

        self.token_embed = nn.Linear(latents + actions, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, d_model))
        self.embed_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, self.d_ff, seq_len, dropout)
            for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)

        # (BS, SEQ, (2 * latents + 1) * gaussians + 2) in the baseline; the
        # reward and terminality heads are separated here for readability.
        self.gmm_linear = nn.Linear(d_model, (2 * latents + 1) * gaussians)
        self.reward_linear = nn.Linear(d_model, 1)
        self.terminal_linear = nn.Linear(d_model, 1)

        # Belief vector consumed by the controller (replaces the LSTM hidden
        # state) and its auxiliary next-latent prediction head.
        self.summary_linear = nn.Linear(d_model, summary_size)
        self.aux_linear = nn.Linear(summary_size, latents)

        self.apply(self._init_weights)
        nn.init.normal_(self.pos_embed, mean=0., std=.02)

    def _init_weights(self, module):
        """ Small normal init, as in GPT-like models. """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0., std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def config(self):
        """ Construction arguments, stored alongside the weights. """
        return {key: getattr(self, key) for key in _CONFIG_KEYS}

    @classmethod
    def from_config(cls, config):
        """ Rebuild a model from the ``config`` entry of a checkpoint. """
        kwargs = {k: v for k, v in config.items() if k in _CONFIG_KEYS}
        return cls(**kwargs)

    def forward(self, actions, latents): # pylint: disable=arguments-differ
        """ Multi-steps forward (teacher forcing).

        :args actions: (SEQ_LEN, BSIZE, ASIZE) torch tensor
        :args latents: (SEQ_LEN, BSIZE, LSIZE) torch tensor

        :returns: mus, sigmas, logpi, rs, ds, summaries, aux_mus
            - mus: (SEQ_LEN, BSIZE, N_GAUSS, LSIZE)
            - sigmas: (SEQ_LEN, BSIZE, N_GAUSS, LSIZE)
            - logpi: (SEQ_LEN, BSIZE, N_GAUSS)
            - rs: (SEQ_LEN, BSIZE)
            - ds: (SEQ_LEN, BSIZE)
            - summaries: (SEQ_LEN, BSIZE, RSIZE) belief vector for the controller
            - aux_mus: (SEQ_LEN, BSIZE, LSIZE) next latent predicted from
              ``summaries`` (auxiliary task, see the training script)
        """
        # The time-major layout is what the baseline uses, while the model is
        # written batch-major; the two transposes are the only place where the
        # layouts meet.
        mus, sigmas, logpi, rs, ds, summaries, aux_mus = \
            self.forward_batch_first(latents.transpose(0, 1),
                                     actions.transpose(0, 1))
        return (mus.transpose(0, 1), sigmas.transpose(0, 1),
                logpi.transpose(0, 1), rs.transpose(0, 1), ds.transpose(0, 1),
                summaries.transpose(0, 1), aux_mus.transpose(0, 1))

    def forward_batch_first(self, latents, actions):
        """ Teacher forced forward on (BSIZE, SEQ_LEN, *) tensors.

        :args latents: (BSIZE, SEQ_LEN, LSIZE) torch tensor
        :args actions: (BSIZE, SEQ_LEN, ASIZE) torch tensor

        :returns: mus, sigmas, logpi, rs, ds, summaries, aux_mus (batch first)
            - mus: (BSIZE, SEQ_LEN, N_GAUSS, LSIZE)
            - sigmas: (BSIZE, SEQ_LEN, N_GAUSS, LSIZE)
            - logpi: (BSIZE, SEQ_LEN, N_GAUSS)
            - rs: (BSIZE, SEQ_LEN)
            - ds: (BSIZE, SEQ_LEN)
            - summaries: (BSIZE, SEQ_LEN, RSIZE)
            - aux_mus: (BSIZE, SEQ_LEN, LSIZE)
        """
        bsize, seq_len = actions.size(0), actions.size(1)
        if seq_len > self.seq_len:
            raise ValueError("sequence of length {} is longer than the model "
                             "context window ({})".format(seq_len, self.seq_len))

        tokens = torch.cat([latents, actions], dim=-1)
        out = self.token_embed(tokens) + self.pos_embed[:, :seq_len]
        out = self.embed_dropout(out)
        for block in self.blocks:
            out = block(out)
        out = self.ln_f(out)

        gmm_outs = self.gmm_linear(out)
        stride = self.gaussians * self.latents

        mus = gmm_outs[:, :, :stride]
        mus = mus.view(bsize, seq_len, self.gaussians, self.latents)

        sigmas = gmm_outs[:, :, stride:2 * stride]
        sigmas = sigmas.view(bsize, seq_len, self.gaussians, self.latents)
        # softplus keeps the standard deviations strictly positive while being
        # better behaved than exp() when the logits drift.
        sigmas = f.softplus(sigmas) + 1e-4

        pi = gmm_outs[:, :, 2 * stride:2 * stride + self.gaussians]
        logpi = f.log_softmax(pi, dim=-1)

        rs = self.reward_linear(out).squeeze(-1)
        ds = self.terminal_linear(out).squeeze(-1)

        summaries = torch.tanh(self.summary_linear(out))
        aux_mus = self.aux_linear(summaries)

        return mus, sigmas, logpi, rs, ds, summaries, aux_mus


class TransformerDynamicsCell(nn.Module):
    """ One-step front-end sharing the weights of a ``TransformerDynamics``.

    Interface is compatible with ``models.mdrnn.MDRNNCell``: it returns
    ``(mus, sigmas, logpi, r, d, next_hidden)``. To keep the controller code
    unchanged, ``hidden`` is a list whose first element is the belief vector
    (same role and shape as the LSTM hidden state) and whose second element is
    the rolling window of past tokens.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    @property
    def latents(self):
        """ Latent size """
        return self.model.latents

    @property
    def actions(self):
        """ Action size """
        return self.model.actions

    @property
    def summary_size(self):
        """ Belief vector size """
        return self.model.summary_size

    def initial_state(self, batch_size=1, device=None, dtype=torch.float32):
        """ Empty history, zero belief vector. """
        model = self.model
        summary = torch.zeros(batch_size, model.summary_size,
                              device=device, dtype=dtype)
        latents = torch.zeros(0, batch_size, model.latents,
                              device=device, dtype=dtype)
        actions = torch.zeros(0, batch_size, model.actions,
                              device=device, dtype=dtype)
        return [summary, (latents, actions)]

    def forward(self, action, latent, hidden): # pylint: disable=arguments-differ
        """ ONE STEP forward.

        :args action: (BSIZE, ASIZE) torch tensor
        :args latent: (BSIZE, LSIZE) torch tensor
        :args hidden: state as returned by ``initial_state`` or by a previous
            call, i.e. ``[summary, (latent_history, action_history)]``

        :returns: mus, sigmas, logpi, r, d, next_hidden
            - mus: (BSIZE, N_GAUSS, LSIZE)
            - sigmas: (BSIZE, N_GAUSS, LSIZE)
            - logpi: (BSIZE, N_GAUSS)
            - r: (BSIZE)
            - d: (BSIZE)
            - next_hidden: updated state
        """
        _, (latent_hist, action_hist) = hidden

        latent_hist = torch.cat([latent_hist, latent.unsqueeze(0)], dim=0)
        action_hist = torch.cat([action_hist, action.unsqueeze(0)], dim=0)
        # Slide the window: only the most recent ``seq_len`` tokens are kept,
        # so position 0 always means "oldest token still visible". Training
        # with ``--min-crop-len`` teaches the model this convention, which is
        # why the first steps of a dream (window shorter than seq_len) behave.
        latent_hist = latent_hist[-self.model.seq_len:]
        action_hist = action_hist[-self.model.seq_len:]

        mus, sigmas, logpi, rs, ds, summaries, _ = self.model.forward_batch_first(
            latent_hist.transpose(0, 1), action_hist.transpose(0, 1))

        next_hidden = [summaries[:, -1], (latent_hist, action_hist)]
        return (mus[:, -1], sigmas[:, -1], logpi[:, -1], rs[:, -1], ds[:, -1],
                next_hidden)


def mixture_mean(mus, logpi):
    """ Deterministic point prediction of a mixture (weights = mixture probs).

    :args mus: (..., N_GAUSS, LSIZE) torch tensor
    :args logpi: (..., N_GAUSS) torch tensor

    :returns: (..., LSIZE) torch tensor
    """
    pi = logpi.exp().unsqueeze(-1)
    return (pi * mus).sum(dim=-2)
