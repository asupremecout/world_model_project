"""Pick a few starting latents for the browser demo.

The demo needs a latent that decodes to a recognisable driving frame. The
honest way to get one is to encode a real rollout frame with the VAE encoder,
but the dataset is not part of this repository, so instead 4096 latents are
sampled from the prior and the ones whose decode looks most like a road scene
are kept: a road occupies a grey vertical band, which shows up as low colour
saturation plus high variance across columns.

Usage:
    python tools/make_seed_latents.py --vae ../world_model_weights/vae/best.tar \
        --out ../web/seeds.json
"""
import argparse
import json

import torch
import torch.nn as nn


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 1024)
        self.deconv1 = nn.ConvTranspose2d(1024, 128, 5, stride=2)
        self.deconv2 = nn.ConvTranspose2d(128, 64, 5, stride=2)
        self.deconv3 = nn.ConvTranspose2d(64, 32, 6, stride=2)
        self.deconv4 = nn.ConvTranspose2d(32, 3, 6, stride=2)

    def forward(self, z):
        h = torch.relu(self.fc1(z)).view(-1, 1024, 1, 1)
        h = torch.relu(self.deconv1(h))
        h = torch.relu(self.deconv2(h))
        h = torch.relu(self.deconv3(h))
        return torch.sigmoid(self.deconv4(h))


def road_score(img):
    """img: (3, 64, 64) in [0, 1]. Higher means more road-like."""
    grey = 1.0 - img.max(dim=0).values + img.min(dim=0).values  # low = saturated
    greyish = (grey > 0.75).float().mean()
    col_var = img.mean(dim=0).mean(dim=0).std()  # structure across columns
    return float(greyish * 4.0 + col_var * 6.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vae', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--samples', type=int, default=4096)
    args = ap.parse_args()

    state = torch.load(args.vae, map_location='cpu')['state_dict']
    net = Decoder()
    net.load_state_dict({k[len('decoder.'):]: v for k, v in state.items()
                         if k.startswith('decoder.')})
    net.eval()

    torch.manual_seed(0)
    z = torch.randn(args.samples, 32)
    with torch.no_grad():
        imgs = net(z)

    scores = torch.tensor([road_score(im) for im in imgs])
    order = torch.argsort(scores, descending=True)

    picked = []
    for idx in order.tolist():
        cand = z[idx]
        # keep the seeds spread out so they do not all look the same
        if all(float((cand - torch.tensor(p)).norm()) > 3.0 for p in picked):
            picked.append(cand.tolist())
        if len(picked) == args.n:
            break

    with open(args.out, 'w') as f:
        json.dump({'latent': 32, 'seeds': picked}, f)

    print('wrote %s with %d seeds' % (args.out, len(picked)))
    print('top scores:', [round(float(scores[i]), 3) for i in order[:args.n]])


if __name__ == '__main__':
    main()
