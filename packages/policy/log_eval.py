"""Run saved policies through metrics.py and put each one into wandb as its own run (group "eval"),
so old and new policies can be compared side by side in the imitate-aria project.

Every run gets: summary numbers eval/<metric> (same names as the val/<metric> logged during training),
and a curve eval/err_cm over eval/seconds_ahead (error vs how far ahead). Baselines are logged too.
"""
from pathlib import Path

import numpy as np
import wandb

from dataset import VAL, WANDB_ENTITY, WANDB_PROJECT, load_aligned, make_samples, split
from load_dataset import REPO_ID, REVISION
from metrics import Context, load_predictor

OUT = Path(__file__).parent / "policies"
VAL = sorted(VAL)      # set in dataset.py
# name -> (checkpoint in policies/ from aina_fit.py, what it is)
POLICIES = {
    "aina-fp cube/box ids": ("aina_best.pt", "aina-fp, 3 wrist points + grasp, cube/box ids, 1000 ep (erky9tjs)"),
    # "aina-fp no ids": ("no_object_ids/aina_best.pt", "aina-fp, 3 wrist points + grasp, no object ids, 1000 ep"),
    # "aina-fp grasp in + done": ("grasp_in_done/aina_best.pt", "as no ids L1 + grasp state input + done flag, 300 ep"),
    "aina-fp no ids L1": ("no_ids_l1/aina_best.pt", "aina-fp, 3 wrist points + grasp, no object ids, L1 loss, 1000 ep"),
}
BASELINES = True       # also log [still], [const_vel], [nearest_train] (the first and last with a grasp flag too)

episodes = load_aligned()
S = make_samples(episodes)
tr, va = split(S["ep"])
ctx = Context(episodes, S, va, tr)   # training set as in aina_fit.py

missing = [f for f, _ in POLICIES.values() if not (OUT / f).exists()]
assert not missing, f"not trained yet: {missing} (comment them out in POLICIES)"
runs = {name: (load_predictor(OUT / f)(S["hand"][va], S["obj"][va], S["grasp_now"][va]), {"file": f, "arch": "aina", "notes": notes})
        for name, (f, notes) in POLICIES.items()}
if BASELINES:
    runs.update({f"[{b}]": ((p, ctx.base_grasp.get(b), None), {"arch": "baseline"}) for b, p in ctx.base.items()})

for name, ((pred, p_grasp, p_done), config) in runs.items():
    m = ctx.evaluate(pred, p_grasp, p_done)
    run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, group="eval", job_type="eval", name=f"eval: {name}",
                     config={**config, "dataset": f"{REPO_ID}@{REVISION}", "val": VAL, "val_samples": int(va.sum())})
    for i, e in enumerate(ctx.per_step(pred)):
        wandb.log({"eval/seconds_ahead": (i + 1) / 10, "eval/err_cm": e}, step=i)
    run.summary.update({f"eval/{k}": v for k, v in m.items()})
    run.finish()
    grasp = f"grasp acc {m['grasp_acc']:.3f}" if "grasp_acc" in m else "no grasp flag"
    print(f"{name:28} rmse {m['rmse_cm']:5.2f} cm  err@1s {m['err_1s_cm']:5.2f} cm  "
          f"speed {m['speed_ratio']:.2f}  {grasp}")
