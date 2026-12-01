"""Run saved policies through metrics.py and put each one into wandb as its own run (group "eval"),
so old and new policies can be compared side by side in the imitate-aria project.

Every run gets: summary numbers eval/<metric> (same names as the val/<metric> logged during training),
and a curve eval/err_cm over eval/seconds_ahead (error vs how far ahead). Baselines are logged too.
"""
from pathlib import Path

import numpy as np
import wandb

from dataset import VAL, load_aligned, make_samples, split
from metrics import Context, load_predictor

OUT = Path(__file__).parent / "policies"
VAL = sorted(VAL)      # set in dataset.py
# name -> (file in policies/, "ours" or "aina", stats file or None, what it is)
POLICIES = {
    # trained on the old Aria-frame data (dataset revision e3c6b7deff), evaluated there:
    # "8pt 2000ep recovery": ("testing/policy_8pts.pt", "ours", None, "2000 ep, recovery, no norm, our aug"),
    # "8pt 2000ep no recovery": ("testing/policy_without_recovery.pt", "ours", None, "2000 ep, no recovery, no norm"),
    # "8pt 10k final": ("testing/policy_10k.pt", "ours", None, "10000 ep (last save 9950), no recovery, no norm"),
    # "8pt norm only": ("testing/policy_with_norm.pt", "ours", "testing/stats.pt", "norm, our aug, stopped at 1300 ep"),
    # "8pt overfit ep8": ("testing/overfit_8pts.pt", "ours", None, "trained on episode 8 only"),
    # robot-frame data (Dec 1):
    "robot ours best": ("policy_best.pt", "ours", None, "robot frame, 1000 ep, no recovery, no norm, our aug"),
    "robot aina best": ("aina_best.pt", "aina", None, "robot frame, AINA network + recipe, 1001 ep, no recovery"),
}
BASELINES = True       # also log [still], [const_vel], [nearest_train]

episodes = load_aligned()
tips, obj, target, ep, t = make_samples(episodes, return_t=True)
tr, va = split(ep)
ctx = Context(episodes, tips, obj, target, ep, t, va, tr)   # training set as in train.py

runs = {name: (load_predictor(OUT / f, arch, OUT / s if s else None)(tips[va], obj[va]),
               {"file": f, "arch": arch, "stats": s, "notes": notes})
        for name, (f, arch, s, notes) in POLICIES.items()}
if BASELINES:
    runs.update({f"[{b}]": (p, {"arch": "baseline"}) for b, p in ctx.base.items()})

for name, (pred, config) in runs.items():
    m = ctx.evaluate(pred)
    run = wandb.init(project="imitate-aria", group="eval", job_type="eval", name=f"eval: {name}",
                     config={**config, "val": VAL, "val_samples": int(va.sum())})
    for i, e in enumerate(ctx.per_step(pred)):
        wandb.log({"eval/seconds_ahead": (i + 1) / 10, "eval/err_cm": e}, step=i)
    run.summary.update({f"eval/{k}": v for k, v in m.items()})
    run.finish()
    print(f"{name:28} rmse {m['rmse_cm']:5.2f} cm  err@1s {m['err_1s_cm']:5.2f} cm  "
          f"reach {m['reach_recall']:.2f}  speed {m['speed_ratio']:.2f}")
