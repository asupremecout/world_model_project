import argparse
import glob
import numpy as np
import torch
from models.vae import VAE
from models.mdrnn import MDRNNCell
from utils.misc import LSIZE, ASIZE, RSIZE

parser = argparse.ArgumentParser()
parser.add_argument('--logdir', type=str, default='exp_dream2')
args = parser.parse_args()

torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ms = torch.load('%s/mdrnn/best.tar' % args.logdir, map_location=device)
print('== logdir %s  MDRNN best epoch %s  test_loss %.6f ==' % (args.logdir, ms.get('epoch'), ms.get('precision')))

vae = VAE(3, LSIZE).to(device)
vs = torch.load('%s/vae/best.tar' % args.logdir, map_location=device)
vae.load_state_dict(vs['state_dict'])
vae.eval()
mdrnn = MDRNNCell(LSIZE, ASIZE, RSIZE, 5).to(device)
mdrnn.load_state_dict({k.strip('_l0'): v for k, v in ms['state_dict'].items()})
mdrnn.eval()


def evaluate(pat):
    files = sorted(glob.glob(pat))[-8:]
    preds, acts = [], []
    for f in files:
        d = np.load(f)
        obs, act, rew = d['observations'], d['actions'], d['rewards']
        T = len(rew)
        if T < 3:
            continue
        x = torch.from_numpy(np.transpose(obs, (0, 3, 1, 2))).float().to(device) / 255.
        with torch.no_grad():
            _, mu, _ = vae(x)
        hidden = [torch.zeros(1, RSIZE).to(device) for _ in range(2)]
        with torch.no_grad():
            for t in range(T - 1):
                a = torch.from_numpy(np.asarray(act[t + 1], dtype=np.float32)).unsqueeze(0).to(device)
                z = mu[t].unsqueeze(0)
                _, _, _, r, _, hidden = mdrnn(a, z, hidden)
                preds.append(r.item())
                # shifted reward (trained target): background 0, tile +3.4
                acts.append(float(rew[t + 1]) + 0.1)
    pred = np.array(preds)
    act = np.array(acts)
    pos = act > 0.09
    print('---- %s ----' % pat)
    print('  steps %d  shifted-actual mean/min/max %.3f/%.3f/%.3f  tile%% %.2f%%' % (
        len(act), act.mean(), act.min(), act.max(), 100 * pos.mean()))
    print('  pred mean/std %.4f/%.4f  MSE(pred,act) %.4f  MSE(0) %.4f' % (
        pred.mean(), pred.std(), np.mean((pred - act) ** 2), np.mean((0.0 - act) ** 2)))
    if pos.sum() > 0:
        print('  @tile: actual %.3f pred %.3f | @non-tile pred %.3f | diff %.4f' % (
            act[pos].mean(), pred[pos].mean(), pred[~pos].mean(), pred[pos].mean() - pred[~pos].mean()))
    print('  corr %.4f' % float(np.corrcoef(pred, act)[0, 1]))


evaluate('datasets/carracing/expert_*/*.npz')
evaluate('datasets/carracing/thread_*/*.npz')
