from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation

from dataset import load_aligned, make_samples
from model import Policy

OUT = Path(__file__).parent / "policies"
MODEL = "policy_10k.pt"     # which trained policy to load
STATS = None                 # "stats.pt" for policies trained with normalization, None for older ones
VAL = [25, 26]               # episodes never trained on
EP = 25                      # the one to animate
N_HAND = 8

tips, obj, target, ep = make_samples(load_aligned())

model = Policy()
model.load_state_dict(torch.load(OUT / MODEL, map_location="cpu"))
model.eval()

if STATS:
    st = torch.load(OUT / STATS)
    mean, std = st["mean"], st["std"]                # (3,) each, from the training run
else:
    mean, std = torch.zeros(3), torch.ones(3)        # no normalization: x stays x


def predict(sel):
    with torch.no_grad():
        x = (torch.from_numpy(tips[sel]).float() - mean) / std
        o = (torch.from_numpy(obj[sel]).float() - mean) / std
        return (model(x, o) * std + mean).numpy()    # (n,30,8,3), back in metres


def rmse(a, b, axis=None):
    return np.sqrt(((a - b) ** 2).mean(axis=axis)) * 100                 # in cm


# ---- numbers ----
all_pred, all_true, all_hold = [], [], []
for e in VAL:
    sel = np.where(ep == e)[0]
    p, y = predict(sel), target[sel]
    hold = np.repeat(tips[sel][:, -1:], 30, axis=1)       # hand stays at the last seen position
    print(f"episode {e}: {len(sel)} samples | model {rmse(p, y):.2f} cm | stay still {rmse(hold, y):.2f} cm")
    all_pred.append(p); all_true.append(y); all_hold.append(hold)

P, Y, H = map(np.concatenate, (all_pred, all_true, all_hold))
print(f"\nall val: model {rmse(P, Y):.2f} cm | stay still {rmse(H, Y):.2f} cm")
print("model by step (1..30):", np.round(rmse(P, Y, axis=(0, 2, 3)), 1))
print("still by step (1..30):", np.round(rmse(H, Y, axis=(0, 2, 3)), 1))
print("model by point (0-4 tips, 5-7 others):", np.round(rmse(P, Y, axis=(0, 1, 3)), 1))
print("still by point:                       ", np.round(rmse(H, Y, axis=(0, 1, 3)), 1))
print("hand travel in next 3 s (cm), mean:", np.round(np.linalg.norm(target[sel][:, -1] - tips[sel][:, -1], axis=-1).mean() * 100, 1))

# ---- animation ----
sel = np.where(ep == EP)[0]
pred = predict(sel)

# fixed axis limits for the whole episode, so the view doesn't jump
pts = np.concatenate([obj[sel, -1].reshape(-1, 3), target[sel].reshape(-1, 3)])
lo, hi = pts.min(axis=0), pts.max(axis=0)

fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(projection="3d")


def draw(j):
    """Draw moment j of the episode."""
    ax.cla()
    s = sel[j]
    ax.scatter(*obj[s, -1].T, s=1, c="lightgray")         # tray + cube now
    for f in range(N_HAND):
        first = f == 0                                    # label only once for the legend
        ax.plot(*tips[s, :, f].T, "k-", lw=1, label="past 1 s" if first else None)
        ax.plot(*target[s, :, f].T, "g-", lw=1, label="real next 3 s" if first else None)
        ax.plot(*pred[j, :, f].T, "r--", lw=1, label="predicted" if first else None)
    ax.scatter(*tips[s, -1].T, c="k", s=15)               # hand points right now
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.set_title(f"episode {EP}, moment {j + 1} of {len(sel)}")
    ax.legend(loc="upper left")


anim = FuncAnimation(fig, draw, frames=len(sel), interval=300)
plt.show()