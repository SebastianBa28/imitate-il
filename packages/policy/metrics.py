"""Metrics that describe HOW a policy's predictions are wrong, not only how much.

Points in metres in, cm / ratios out. The 8 hand points (dataset meta/info.json):
0-4 fingertips thumb..pinky, 5 wrist, 6 index knuckle, 7 pinky knuckle.

    ctx = Context(episodes, tips, obj, target, ep, t, val_mask, train_mask)   # once
    m = ctx.evaluate(pred)          # pred (n_val, 30, 8, 3) in metres -> dict of numbers
"""
import numpy as np
import torch

from dataset import load_aligned  # noqa: F401  (puts packages/data on sys.path)
from load_dataset import CUBE, TRAY

THUMB, INDEX = 0, 1
TIPS = [0, 1, 2, 3, 4]
PALM = [5, 6, 7]                      # wrist + 2 knuckles: where the robot's palm/arm goes
HORIZONS = {"0.1s": 0, "0.5s": 4, "1s": 9, "2s": 19, "3s": 29}   # step index in the 30 predicted steps
MOVE_MIN = 0.03                       # m: the real palm must move this much to judge direction/speed
OPEN_MIN = 0.01                       # m: the real hand opening must change this much to judge open/close
REACH = 0.06                          # m: fingertip centre this close to the cube centre = "at the cube"
PHASES = ("reach", "carry", "after")  # before the cube moves / cube moving / cube put down


def dist(a, b):
    return np.linalg.norm(a - b, axis=-1)


def palm(p):
    return p[..., PALM, :].mean(-2)


def tip_centre(p):
    return p[..., TIPS, :].mean(-2)


def opening(p):
    return dist(p[..., THUMB, :], p[..., INDEX, :])


class Context:
    """Everything about the validation samples that doesn't depend on the model, computed once."""

    def __init__(self, episodes, tips, obj, target, ep, t, val_mask, train_mask):
        self.past, self.true = tips[val_mask], target[val_mask]
        self.ep, self.t = ep[val_mask], t[val_mask]
        # cube / tray centre at every frame of every episode (real positions, all 700 points)
        cube_ep = {i: np.nanmean(e["obj"][:, CUBE], axis=1) for i, e in episodes.items()}
        tray_ep = {i: np.nanmean(e["obj"][:, TRAY], axis=1) for i, e in episodes.items()}

        def future(track, e, tt):          # the 30 frames after tt, clipped at the end like the targets
            return track[e][np.minimum(np.arange(tt + 1, tt + 31), len(track[e]) - 1)]

        self.cube = np.stack([future(cube_ep, e, tt) for e, tt in zip(self.ep, self.t)])   # (n,30,3)
        self.tray = np.stack([future(tray_ep, e, tt) for e, tt in zip(self.ep, self.t)])
        self.phase = np.array([self._phase(cube_ep[e], tt) for e, tt in zip(self.ep, self.t)])

        # simple baselines: a policy that can't beat these hasn't learned much
        last = self.past[:, -1:]                                       # (n,1,8,3)
        steps = np.arange(1, 31)[None, :, None, None]
        self.base = {
            "still": np.repeat(last, 30, axis=1),                      # hand stays where it is
            "const_vel": last + steps * (self.past[:, -1] - self.past[:, -4])[:, None] / 3,   # keeps its speed
        }
        cube_now = lambda e_, t_: np.stack([cube_ep[e][tt] for e, tt in zip(e_, t_)])
        tr = train_mask
        self.base["nearest_train"], self.ood = self._nearest(
            self.past, cube_now(self.ep, self.t),
            tips[tr], target[tr], cube_now(ep[tr], t[tr]), ep[tr])

    @staticmethod
    def _phase(cube, tt):
        """reach: the cube hasn't moved yet; carry: it moves within +-0.5 s; after: it was moved and rests."""
        T = len(cube)
        moved = np.linalg.norm(cube[tt] - cube[0]) > 0.02
        near = cube[max(0, tt - 5):min(T, tt + 6)]
        moving = np.linalg.norm(near[-1] - near[0]) > 0.02
        return "carry" if moving else ("after" if moved else "reach")

    @staticmethod
    def _nearest(past, cube, tr_past, tr_target, tr_cube, tr_ep):
        """Copy the future of the most similar training moment (similar past hand motion + cube place),
        moved to start from our hand. Also: how far validation moments are from anything in training,
        compared to how far training moments are from OTHER training episodes (ood_ratio > 1: unfamiliar)."""
        def feats(p, c):    # scaled so the distance is sqrt(mean hand diff^2 + mean cube diff^2)
            return np.concatenate([p.reshape(len(p), -1) / np.sqrt(p[0].size), c / np.sqrt(3)], axis=1)

        def d2(a, b):
            return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T, 0)

        fv, ft = feats(past, cube), feats(tr_past, tr_cube)
        dv = d2(fv, ft)
        nn = dv.argmin(1)
        pred = past[:, -1:] + tr_target[nn] - tr_past[nn, -1:]
        dt = d2(ft, ft)
        dt[tr_ep[:, None] == tr_ep[None]] = np.inf                     # only other episodes
        ood = {"nn_dist_val_cm": 100 * np.median(np.sqrt(dv.min(1))),
               "nn_dist_train_cm": 100 * np.median(np.sqrt(dt.min(1)))}
        ood["ood_ratio"] = ood["nn_dist_val_cm"] / ood["nn_dist_train_cm"]
        return pred, ood

    def per_step(self, pred):
        """Mean point error (cm) at each of the 30 future steps."""
        return 100 * dist(pred, self.true).mean(axis=(0, 2))

    def evaluate(self, pred):
        true, last = self.true, self.past[:, -1]
        m = {}
        err = dist(pred, true)                                         # (n,30,8) metres
        # --- how far off ---
        m["rmse_cm"] = 100 * np.sqrt(((pred - true) ** 2).mean())      # the number train.py prints
        m["ade_cm"] = 100 * err.mean()                                 # mean distance per point
        for name, k in HORIZONS.items():
            m[f"err_{name}_cm"] = 100 * err[:, k].mean()
        m["err_tips_cm"] = 100 * err[..., TIPS].mean()
        m["err_palm_cm"] = 100 * err[..., PALM].mean()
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
        # --- grasp: does the hand open / close like the human's? ---
        ao, at, al = opening(pred), opening(true), opening(last)
        m["opening_err_cm"] = 100 * np.abs(ao - at).mean()
        m["opening_err_1s_cm"] = 100 * np.abs(ao[:, 9] - at[:, 9]).mean()
        ch_t, ch_p = at[:, 9] - al, ao[:, 9] - al
        ok = np.abs(ch_t) > OPEN_MIN
        m["opening_dir_ok"] = (np.sign(ch_t) == np.sign(ch_p))[ok].mean() if ok.any() else np.nan
        # --- task: going to the cube, then the tray? ---
        dc_t, dc_p = dist(tip_centre(true), self.cube), dist(tip_centre(pred), self.cube)
        m["cube_dist_err_cm"] = 100 * np.abs(dc_p - dc_t).mean()
        reach_t, reach_p = dc_t.min(1) < REACH, dc_p.min(1) < REACH
        m["reach_recall"] = (reach_t & reach_p).sum() / max(reach_t.sum(), 1)     # real reaches it predicts
        m["reach_precision"] = (reach_t & reach_p).sum() / max(reach_p.sum(), 1)  # predicted reaches that are real
        m["tray_dist_err_3s_cm"] = 100 * np.abs(dist(tip_centre(pred)[:, -1], self.tray[:, -1])
                                                - dist(tip_centre(true)[:, -1], self.tray[:, -1])).mean()
        for ph in PHASES:
            sel = self.phase == ph
            m[f"ade_{ph}_cm"] = 100 * err[sel].mean() if sel.any() else np.nan
        return m


def load_predictor(path, arch="ours", stats=None):
    """-> function (tips, obj) numpy metres -> (n,30,8,3) numpy metres.
    arch "ours": model.Policy state_dict, stats = path of stats.pt or None (no normalization).
    arch "aina": a checkpoint from aina_fit.py (weights + mean/std inside)."""
    if arch == "aina":
        from aina_model import AinaPolicy
        ck = torch.load(path, map_location="cpu")
        model = AinaPolicy()
        model.load_state_dict(ck["model"])
        mean, std = ck["mean"], ck["std"]
    else:
        from model import Policy
        model = Policy()
        model.load_state_dict(torch.load(path, map_location="cpu"))
        if stats:
            st = torch.load(stats, map_location="cpu")
            mean, std = st["mean"], st["std"]
        else:
            mean, std = torch.zeros(3), torch.ones(3)
    model.eval()

    def predict(tips, obj, chunk=64):
        out = []
        with torch.no_grad():
            for k in range(0, len(tips), chunk):
                x = (torch.from_numpy(tips[k:k + chunk]).float() - mean) / std
                o = (torch.from_numpy(obj[k:k + chunk]).float() - mean) / std
                if arch == "aina":
                    y = model.predict_action(torch.cat([o, x], dim=2))   # objects first, hand last
                else:
                    y = model(x, o)
                out.append((y * std + mean).numpy())
        return np.concatenate(out)

    return predict
