"""Metrics that describe HOW a policy's predictions are wrong, not only how much.

Points in metres in, cm / ratios out. The policy's 3 hand points (dataset.HAND): wrist, index knuckle,
pinky knuckle; their mean is the "palm" (where the robot's palm / arm goes). The grasp flag (dataset
observation.grasp, 1 = hand closed) is predicted for each of the 30 future steps as a probability.

    S = make_samples(episodes)                          # dataset.py
    ctx = Context(episodes, S, val_mask, train_mask)    # once
    m = ctx.evaluate(pred, p_grasp)   # pred (n_val,30,3,3) metres, p_grasp (n_val,30) or None -> dict of numbers
"""
import numpy as np
import torch

from dataset import PHASE_NAMES, load_aligned  # noqa: F401  (load_aligned: puts packages/data on sys.path)
from load_dataset import BOX, CUBE, FPS

HORIZONS = {"0.1s": 0, "0.5s": 4, "1s": 9, "2s": 19, "3s": 29}   # step index in the 30 predicted steps
MOVE_MIN = 0.03                       # m: the real palm must move this much to judge direction/speed
PHASES = tuple(v for k, v in PHASE_NAMES.items() if k >= 0)       # approach, closing, holding, opening, retreat


def dist(a, b):
    return np.linalg.norm(a - b, axis=-1)


def palm(p):
    return p.mean(-2)


class Context:
    """Everything about the validation samples that doesn't depend on the model, computed once."""

    def __init__(self, episodes, S, val_mask, train_mask):
        v, tr = val_mask, train_mask
        self.past, self.true = S["hand"][v], S["target"][v]
        self.grasp, self.grasp_now = S["grasp"][v] > 0.5, S["grasp_now"][v] > 0.5
        self.done = S["done"][v] > 0.5
        self.ep, self.t = S["ep"][v], S["t"][v]
        self.phase = np.array([PHASE_NAMES[int(p)] for p in S["phase"][v]])
        # cube / box centre at every frame of every episode (all their points)
        cube_ep = {i: np.nanmean(e["obj"][:, CUBE], axis=1) for i, e in episodes.items()}
        box_ep = {i: np.nanmean(e["obj"][:, BOX], axis=1) for i, e in episodes.items()}

        def future(track, e, tt):          # the 30 frames after tt, clipped at the end like the targets
            return track[e][np.minimum(np.arange(tt + 1, tt + 31), len(track[e]) - 1)]

        self.cube = np.stack([future(cube_ep, e, tt) for e, tt in zip(self.ep, self.t)])   # (n,30,3)
        self.box = np.stack([future(box_ep, e, tt) for e, tt in zip(self.ep, self.t)])

        # simple baselines: a policy that can't beat these hasn't learned much. Trajectory and grasp baselines
        # with the same name belong together ("still": the hand stays where it is and as it is).
        last = self.past[:, -1:]                                       # (n,1,3,3)
        steps = np.arange(1, 31)[None, :, None, None]
        self.base = {
            "still": np.repeat(last, 30, axis=1),
            "const_vel": last + steps * (self.past[:, -1] - self.past[:, -4])[:, None] / 3,   # keeps its speed
        }
        self.base_grasp = {"still": np.repeat(self.grasp_now[:, None], 30, axis=1).astype(float)}
        cube_now = lambda e_, t_: np.stack([cube_ep[e][tt] for e, tt in zip(e_, t_)])
        nn, self.ood = self._nearest(self.past, cube_now(self.ep, self.t),
                                     S["hand"][tr], cube_now(S["ep"][tr], S["t"][tr]), S["ep"][tr])
        self.base["nearest_train"] = last + S["target"][tr][nn] - S["hand"][tr][nn, -1:]
        self.base_grasp["nearest_train"] = S["grasp"][tr][nn]

    @staticmethod
    def _nearest(past, cube, tr_past, tr_cube, tr_ep):
        """Index of the most similar training moment (similar past hand motion + cube place); the baseline copies
        its future, moved to start from our hand, and its grasp flags. Also: how far validation moments are from
        anything in training, compared to how far training moments are from OTHER training episodes
        (ood_ratio > 1: unfamiliar)."""
        def feats(p, c):    # scaled so the distance is sqrt(mean hand diff^2 + mean cube diff^2)
            return np.concatenate([p.reshape(len(p), -1) / np.sqrt(p[0].size), c / np.sqrt(3)], axis=1)

        def d2(a, b):
            return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T, 0)

        fv, ft = feats(past, cube), feats(tr_past, tr_cube)
        dv = d2(fv, ft)
        dt = d2(ft, ft)
        dt[tr_ep[:, None] == tr_ep[None]] = np.inf                     # only other episodes
        ood = {"nn_dist_val_cm": 100 * np.median(np.sqrt(dv.min(1))),
               "nn_dist_train_cm": 100 * np.median(np.sqrt(dt.min(1)))}
        ood["ood_ratio"] = ood["nn_dist_val_cm"] / ood["nn_dist_train_cm"]
        return dv.argmin(1), ood

    def per_step(self, pred):
        """Mean point error (cm) at each of the 30 future steps."""
        return 100 * dist(pred, self.true).mean(axis=(0, 2))

    def evaluate(self, pred, p_grasp=None, p_done=None):
        true, last = self.true, self.past[:, -1]
        m = {}
        err = dist(pred, true)                                         # (n,30,3) metres
        # --- how far off ---
        m["rmse_cm"] = 100 * np.sqrt(((pred - true) ** 2).mean())      # val_cm in aina_fit.py
        m["ade_cm"] = 100 * err.mean()                                 # mean distance per point
        for name, k in HORIZONS.items():
            m[f"err_{name}_cm"] = 100 * err[:, k].mean()
        # --- better than simple tricks? (1 = perfect, 0 = as good as the trick, < 0 = worse) ---
        for b, bp in self.base.items():
            eb = dist(bp, true)
            m[f"skill_vs_{b}"] = 1 - err.mean() / eb.mean()
            m[f"skill_1s_vs_{b}"] = 1 - err[:, 9].mean() / eb[:, 9].mean()
        # --- motion of the palm: right direction? right speed? smooth? ---
        pp, tp, lp = palm(pred), palm(true), palm(last)
        for name, k in (("1s", 9), ("3s", 29)):
            dp, dt = pp[:, k] - lp, tp[:, k] - lp
            ok = np.linalg.norm(dt, axis=-1) > MOVE_MIN
            cos = (dp * dt).sum(-1) / (np.linalg.norm(dp, axis=-1) * np.linalg.norm(dt, axis=-1) + 1e-9)
            m[f"dir_cos_{name}"] = cos[ok].mean() if ok.any() else np.nan       # 1 = same direction
            m[f"dir_ok_{name}"] = (cos[ok] > 0.7).mean() if ok.any() else np.nan  # share within ~45 deg
        path = lambda p: np.linalg.norm(np.diff(np.concatenate([lp[:, None], p], 1), axis=1), axis=-1).sum(1)
        ok = path(tp) > MOVE_MIN
        m["speed_ratio"] = np.median(path(pp)[ok] / path(tp)[ok]) if ok.any() else np.nan   # 1 = right speed
        acc = lambda p: np.linalg.norm(np.diff(p, n=2, axis=1), axis=-1).mean()
        m["jerkiness_ratio"] = acc(pred) / acc(true)                   # > 1: shakier than the human
        nxt = np.where((self.ep[1:] == self.ep[:-1]) & (self.t[1:] == self.t[:-1] + 1))[0]
        m["replan_jump_cm"] = 100 * dist(pred[nxt, 1:], pred[nxt + 1, :-1]).mean()   # 0 = new plan continues the old
        # --- task: going to the cube, then the box? (palm distance, predicted vs real) ---
        m["cube_dist_err_cm"] = 100 * np.abs(dist(pp, self.cube) - dist(tp, self.cube)).mean()
        m["box_dist_err_3s_cm"] = 100 * np.abs(dist(pp[:, -1], self.box[:, -1]) - dist(tp[:, -1], self.box[:, -1])).mean()
        for ph in PHASES:
            sel = self.phase == ph
            m[f"ade_{ph}_cm"] = 100 * err[sel].mean() if sel.any() else np.nan
        if p_grasp is not None:
            m.update(self.grasp_metrics(p_grasp))
        if p_done is not None:
            m.update(self.done_metrics(p_done))
        return m

    def done_metrics(self, p):
        """p (n,30): predicted probability that the task is over at each future step (real: the demo's last
        frame reached). "now" = the next step, what a controller would stop on."""
        d, q = self.done, p > 0.5
        m = {"done_acc": (q == d).mean(), "done_f1": 2 * (q & d).sum() / max(q.sum() + d.sum(), 1)}
        over, far = d[:, 0], ~d.any(1)                  # over at the next step / not over within 3 s
        m["done_now_recall"] = q[over, 0].mean() if over.any() else np.nan       # stops when the demo is over
        m["done_now_false_rate"] = q[far, 0].mean() if far.any() else np.nan     # stops with > 3 s of demo left
        return m

    def grasp_metrics(self, p):
        """p (n,30): predicted probability that the hand is closed at each future step."""
        g, q, now = self.grasp, p > 0.5, self.grasp_now[:, None]
        m = {"grasp_acc": (q == g).mean()}
        for name, k in HORIZONS.items():
            m[f"grasp_acc_{name}"] = (q[:, k] == g[:, k]).mean()
        tp = (q & g).sum()
        m["grasp_f1"] = 2 * tp / max(q.sum() + g.sum(), 1)
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        m["grasp_bce"] = -(g * np.log(pc) + (~g) * np.log(1 - pc)).mean()
        still = (self.base_grasp["still"] > 0.5) == g
        m["grasp_skill_vs_still"] = 1 - (1 - m["grasp_acc"]) / max(1 - still.mean(), 1e-9)   # 1 perfect, 0 same

        # switches: the first future step whose flag differs from the flag now (close: 0 -> 1, open: 1 -> 0)
        def first_switch(f):
            sw = f != now
            return np.where(sw.any(1), sw.argmax(1), -1)

        kt, kp = first_switch(g), first_switch(q)
        for name, closed in (("close", False), ("open", True)):
            sel = now[:, 0] == closed
            real, none = sel & (kt >= 0), sel & (kt < 0)
            both = real & (kp >= 0)
            m[f"{name}_recall"] = (kp[real] >= 0).mean() if real.any() else np.nan     # real switches predicted in 3 s
            m[f"{name}_timing_err_s"] = np.abs(kp[both] - kt[both]).mean() / FPS if both.any() else np.nan
            m[f"{name}_timing_bias_s"] = (kp[both] - kt[both]).mean() / FPS if both.any() else np.nan  # > 0: late
            m[f"{name}_false_rate"] = (kp[none] >= 0).mean() if none.any() else np.nan  # switch predicted, none comes
        for ph in PHASES:
            sel = self.phase == ph
            m[f"grasp_acc_{ph}"] = (q[sel] == g[sel]).mean() if sel.any() else np.nan
        return m


def load_predictor(path):
    """-> function (hand, obj, grasp_now=None) numpy metres -> (trajectory (n,30,3,3) numpy metres, grasp
    probability (n,30), done probability (n,30) or None without a done head). grasp_now (n,): is the hand closed
    now (0 / 1), for models trained with the grasp state as input (None = unknown; other models ignore it).
    path: a checkpoint from aina_fit.py (weights, mean/std, object labels and options inside)."""
    from aina_model import AinaPolicy
    ck = torch.load(path, map_location="cpu")
    model = AinaPolicy(ck.get("object_ids"),      # None: trained without object labels
                       grasp_input=ck.get("grasp_input", False), done_head=ck.get("done_head", False))
    model.load_state_dict(ck["model"])
    mean, std = ck["mean"], ck["std"]
    model.eval()

    def predict(hand, obj, grasp_now=None, chunk=64):
        trajs, probs, dones = [], [], []
        with torch.no_grad():
            for k in range(0, len(hand), chunk):
                x = (torch.from_numpy(hand[k:k + chunk]).float() - mean) / std
                o = (torch.from_numpy(obj[k:k + chunk]).float() - mean) / std
                s = None if grasp_now is None else torch.from_numpy(np.asarray(grasp_now[k:k + chunk])).long()
                y, p, d = model.predict_action(torch.cat([o, x], dim=2), s)   # objects first, hand last
                trajs.append((y * std + mean).numpy())
                probs.append(p.numpy())
                dones.append(None if d is None else d.numpy())
        return np.concatenate(trajs), np.concatenate(probs), None if dones[0] is None else np.concatenate(dones)

    return predict
