"""Export the trained VAE decoder and MDN-RNN/LSTM to a flat binary for the web demo.

Usage:
    python tools/export_web_weights.py --vae ../weights/vae_best.tar \
        --mdrnn ../weights/mdrnn_best.tar --out web

Writes ``weights.bin`` (little-endian float32, tensors concatenated in the
order listed in ``weights.json``) and ``weights.json``::

    {"tensors": [{"name": "vae.decoder.fc1.weight", "shape": [1024, 32],
                  "offset": 0, "count": 32768}, ...],
     "meta": {...}}

Only the pieces the browser needs are exported: the decoder half of the VAE
(the encoder is not used, the demo starts from a sampled latent) and the
one-step MDN-RNN cell (LSTM + mixture head).
"""
import argparse
import json
import os
import struct

import numpy as np
import torch

# Layer order matters only for readability of weights.json; the browser looks
# tensors up by name.
VAE_KEYS = [
    ('vae.decoder.fc1.weight', 'decoder.fc1.weight'),
    ('vae.decoder.fc1.bias', 'decoder.fc1.bias'),
    ('vae.decoder.deconv1.weight', 'decoder.deconv1.weight'),
    ('vae.decoder.deconv1.bias', 'decoder.deconv1.bias'),
    ('vae.decoder.deconv2.weight', 'decoder.deconv2.weight'),
    ('vae.decoder.deconv2.bias', 'decoder.deconv2.bias'),
    ('vae.decoder.deconv3.weight', 'decoder.deconv3.weight'),
    ('vae.decoder.deconv3.bias', 'decoder.deconv3.bias'),
    ('vae.decoder.deconv4.weight', 'decoder.deconv4.weight'),
    ('vae.decoder.deconv4.bias', 'decoder.deconv4.bias'),
]

# MDRNN (multi-step) stores the LSTM weights as *_l0; the cell used in the
# browser wants them with the standard PyTorch LSTM names.
MDRNN_KEYS = [
    ('rnn.weight_ih', 'rnn.weight_ih_l0', True),
    ('rnn.weight_hh', 'rnn.weight_hh_l0', True),
    ('rnn.bias_ih', 'rnn.bias_ih_l0', True),
    ('rnn.bias_hh', 'rnn.bias_hh_l0', True),
    ('gmm_linear.weight', 'gmm_linear.weight', False),
    ('gmm_linear.bias', 'gmm_linear.bias', False),
]


def load_state(path):
    state = torch.load(path, map_location='cpu')
    return state.get('state_dict', state)


def gather_vae(state):
    out = []
    for web_name, key in VAE_KEYS:
        if key not in state:
            raise KeyError('missing %s in vae checkpoint' % key)
        out.append((web_name, state[key].detach().cpu().numpy()))
    return out


def gather_mdrnn(state):
    out = []
    for web_name, key, strip in MDRNN_KEYS:
        if key not in state:
            # fall back to the *_l0-free spelling
            key2 = key.replace('_l0', '')
            if key2 in state:
                key = key2
            else:
                raise KeyError('missing %s in mdrnn checkpoint' % web_name)
        out.append((web_name, state[key].detach().cpu().numpy()))
    return out


def gather_transformer(state):
    """Flatten the transformer checkpoint into ``tf.*`` tensors."""
    out = [('tf.pos_embed', state['pos_embed'])]
    simple = ['token_embed', 'ln_f', 'gmm_linear', 'reward_linear',
              'terminal_linear', 'summary_linear']
    for name in simple:
        out.append(('tf.%s.weight' % name, state[name + '.weight']))
        out.append(('tf.%s.bias' % name, state[name + '.bias']))
    for i in range(2):
        pre = 'blocks.%d.' % i
        parts = {
            'ln1': ['weight', 'bias'],
            'attn.qkv': ['weight', 'bias'],
            'attn.proj': ['weight', 'bias'],
            'ln2': ['weight', 'bias'],
            'mlp.0': ['weight', 'bias'],
            'mlp.2': ['weight', 'bias'],
        }
        for part, suffixes in parts.items():
            for suf in suffixes:
                key = pre + part + '.' + suf
                out.append(('tf.%s%s.%s' % (pre, part, suf), state[key]))
    return [(n, v.detach().cpu().numpy()) for n, v in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vae', required=True)
    ap.add_argument('--mdrnn', required=True)
    ap.add_argument('--transformer', default=None,
                    help='Transformer dynamics checkpoint to include as well.')
    ap.add_argument('--out', default='web')
    args = ap.parse_args()

    vae_state = load_state(args.vae)
    mdrnn_state = load_state(args.mdrnn)

    tensors = gather_vae(vae_state) + gather_mdrnn(mdrnn_state)
    if args.transformer:
        tensors += gather_transformer(load_state(args.transformer))

    os.makedirs(args.out, exist_ok=True)
    manifest = {'tensors': [], 'meta': {}}
    offset = 0
    chunks = []
    for name, arr in tensors:
        arr = np.ascontiguousarray(arr.astype(np.float32))
        flat = arr.reshape(-1)
        manifest['tensors'].append({
            'name': name,
            'shape': list(arr.shape),
            'offset': offset,
            'count': int(flat.size),
        })
        chunks.append(flat.tobytes())
        offset += flat.size

    blob = b''.join(chunks)
    bin_path = os.path.join(args.out, 'weights.bin')
    with open(bin_path, 'wb') as f:
        f.write(blob)

    manifest['meta'] = {
        'bytes': len(blob),
        'params': int(offset),
        'latent': 32,
        'hidden': 256,
        'actions': 3,
        'gaussians': 5,
    }

    json_path = os.path.join(args.out, 'weights.json')
    with open(json_path, 'w') as f:
        json.dump(manifest, f, indent=1)

    print('wrote %s (%.1f MB) and %s' % (bin_path, len(blob) / 1e6, json_path))
    print('params: %d' % offset)
    for t in manifest['tensors']:
        print('  %-28s %s' % (t['name'], t['shape']))


if __name__ == '__main__':
    main()
