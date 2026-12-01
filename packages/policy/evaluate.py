from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from dataset import VAL, load_aligned, make_samples, split
from metrics import HORIZONS, PHASES, Context, load_predictor, opening, tip_centre

OUT = Path(__file__).parent / "policies"
# name -> (file in policies/, "ours" or "aina", stats file or None). ours: stats only if trained with NORMALIZE
MODELS = {
    "ours": ("policy_best.pt", "ours", None),
    # "aina": ("aina_best.pt", "aina", None),           # aina checkpoints carry their own mean/std
    # policies/testing/ were trained on the old Aria-frame data: not comparable on the robot-frame data
}
VAL = sorted(VAL)            # episodes never trained on (set in dataset.py)
EP = 18                      # the one to plot over time and animate
ANIMATE = True               # 3D animation of the first model in MODELS
N_HAND = 8

episodes = load_aligned()
tips, obj, target, ep, t = make_samples(episodes, return_t=True)
tr, va = split(ep)                                    # the training samples, as in train.py
ctx = Context(episodes, tips, obj, target, ep, t, va, tr)

preds = {name: load_predictor(OUT / f, arch, OUT / s if s else None)(tips[va], obj[va])
         for name, (f, arch, s) in MODELS.items()}
baselines = {f"[{b}]": p for b, p in ctx.base.items()}   # in brackets: not a model
results = {name: ctx.evaluate(p) for name, p in {**preds, **baselines}.items()}

# ---- table ----
GROUPS = [
    ("how far off (cm, lower is better)",
     ["rmse_cm", "ade_cm"] + [f"err_{h}_cm" for h in HORIZONS] + ["err_tips_cm", "err_palm_cm"]),
    ("by phase: mean error (cm)", [f"ade_{p}_cm" for p in PHASES]),
    ("better than simple tricks? (1 perfect, 0 same, < 0 worse)",
     [k for k in results[next(iter(results))] if k.startswith("skill")]),
    ("palm motion (dir: 1 = right direction; speed: 1 = right speed; jerkiness: 1 = as smooth as human)",
     ["dir_cos_1s", "dir_ok_1s", "dir_cos_3s", "dir_ok_3s", "speed_ratio", "jerkiness_ratio", "replan_jump_cm"]),
    ("grasp: thumb-index opening", ["opening_err_cm", "opening_err_1s_cm", "opening_dir_ok"]),
    ("task: cube and tray", ["cube_dist_err_cm", "reach_recall", "reach_precision", "tray_dist_err_3s_cm"]),
]
names = list(results)
width = max(14, *(len(n) + 2 for n in names))
print(f"\nvalidation episodes {VAL}: {va.sum()} moments | phases:",
      {p: int((ctx.phase == p).sum()) for p in PHASES})
print("how familiar is validation? median distance to the nearest training moment: "
      f"val {ctx.ood['nn_dist_val_cm']:.1f} cm, train vs other train episodes "
      f"{ctx.ood['nn_dist_train_cm']:.1f} cm (ratio {ctx.ood['ood_ratio']:.2f}, > 1 = less familiar)")
for title, keys in GROUPS:
    print(f"\n-- {title}")
    print(f"{'':24}" + "".join(f"{n:>{width}}" for n in names))
    for k in keys:
        print(f"{k:24}" + "".join(f"{results[n][k]:>{width}.2f}" for n in names))
for name, p in preds.items():
    per_ep = {e: 100 * np.sqrt(((p[ctx.ep == e] - ctx.true[ctx.ep == e]) ** 2).mean()) for e in VAL}
    print(f"\n{name}: rmse per episode", {e: round(float(v), 2) for e, v in per_ep.items()})

# ---- plots ----
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
steps = np.arange(1, 31) / 10                          # seconds ahead
for name, p in {**preds, **baselines}.items():
    axs[0, 0].plot(steps, ctx.per_step(p), "--" if name.startswith("[") else "-", label=name)
axs[0, 0].set(xlabel="seconds ahead", ylabel="mean point error (cm)", title="error vs how far ahead")
axs[0, 0].legend()

x = np.arange(len(PHASES))
w = 0.8 / len(results)
for i, name in enumerate(names):
    axs[0, 1].bar(x + i * w, [results[name][f"ade_{p}_cm"] for p in PHASES], w, label=name)
axs[0, 1].set_xticks(x + 0.4 - w / 2, [f"{p} ({(ctx.phase == p).sum()})" for p in PHASES])
axs[0, 1].set(ylabel="mean point error (cm)", title="error by phase of the task (number of moments)")
axs[0, 1].legend()

sel = ctx.ep == EP
time_s = ctx.t[sel] / 10
cube_1s = ctx.cube[sel, 9]                               # where the cube is 1 s later
axs[1, 0].plot(time_s, 100 * np.linalg.norm(tip_centre(ctx.true[sel, 9]) - cube_1s, axis=-1), "k", lw=2, label="real")
axs[1, 1].plot(time_s, 100 * opening(ctx.true[sel, 9]), "k", lw=2, label="real")
for name, p in preds.items():
    axs[1, 0].plot(time_s, 100 * np.linalg.norm(tip_centre(p[sel, 9]) - cube_1s, axis=-1), label=name)
    axs[1, 1].plot(time_s, 100 * opening(p[sel, 9]), label=name)
axs[1, 0].set(xlabel=f"time in episode {EP} (s)", ylabel="cm",
              title="fingertips to cube distance, 1 s ahead (real vs predicted)")
axs[1, 1].set(xlabel=f"time in episode {EP} (s)", ylabel="cm", title="thumb-index opening, 1 s ahead")
axs[1, 0].legend(); axs[1, 1].legend()
fig.tight_layout()
fig.savefig(OUT / "evaluation.png", dpi=120)
print(f"\nplots saved to {OUT / 'evaluation.png'}")

# ---- animation (first model) ----
if ANIMATE:
    first = next(iter(preds))
    sel = np.where(ep == EP)[0]
    pred = preds[first][ctx.ep == EP]

    # fixed axis limits for the whole episode, so the view doesn't jump
    pts = np.concatenate([obj[sel, -1].reshape(-1, 3), target[sel].reshape(-1, 3)])
    lo, hi = pts.min(axis=0), pts.max(axis=0)

    fig3 = plt.figure(figsize=(8, 7))
    ax = fig3.add_subplot(projection="3d")

    def draw(j):
        """Draw moment j of the episode."""
        ax.cla()
        s = sel[j]
        ax.scatter(*obj[s, -1].T, s=1, c="lightgray")         # tray + cube now
        for f in range(N_HAND):
            label = f == 0                                    # label only once for the legend
            ax.plot(*tips[s, :, f].T, "k-", lw=1, label="past 1 s" if label else None)
            ax.plot(*target[s, :, f].T, "g-", lw=1, label="real next 3 s" if label else None)
            ax.plot(*pred[j, :, f].T, "r--", lw=1, label=f"predicted ({first})" if label else None)
        ax.scatter(*tips[s, -1].T, c="k", s=15)               # hand points right now
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(hi - lo)
        ax.set_title(f"episode {EP}, moment {j + 1} of {len(sel)}")
        ax.legend(loc="upper left")

    anim = FuncAnimation(fig3, draw, frames=len(sel), interval=300)
plt.show()
