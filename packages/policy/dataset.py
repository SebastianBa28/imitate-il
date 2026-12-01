import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "data"))

from align import ANCHOR, align_episode
from load_dataset import clean, load_table, prepare_arrays, split_episodes

T_IN, T_OUT, N_POINTS = 10, 30, 500

# --- data settings shared by train.py, aina_fit.py, evaluate.py, log_eval.py ---
ALIGN = False          # False: the dataset is already in the robot frame (REVISION in load_dataset.py)
VAL = {18, 19, 40, 45, 52}   # held out: nov27_23, nov27_24, nov30_12, nov30_17, nov30_24 (~10% of frames)
FIRST_TRAIN = 2        # episodes 0 and 1 are the recovery ("drop") demos: not trained on
BELOW_TABLE = -0.03    # m: an episode is cut where a hand point first goes this far below the table


def cut_below_table(e: dict) -> dict:
    """End the episode where the hand first goes below the table (hand pulled off the table edge)."""
    low = np.where(np.nanmin(e["tips"][..., 2], axis=1) < BELOW_TABLE)[0]
    return {k: v[:low[0]] for k, v in e.items()} if len(low) else e


def load_aligned() -> dict:
    raw = clean(split_episodes(*prepare_arrays(load_table())))
    if not ALIGN:
        return {i: cut_below_table(e) for i, e in raw.items()}
    return {i: align_episode(e, raw[ANCHOR]) for i, e in raw.items()}


def split(ep: np.ndarray):
    """Sample episode numbers -> (train, val) masks."""
    va = np.isin(ep, list(VAL))
    return ~va & (ep >= FIRST_TRAIN), va


def window_indices(t: int, T: int):
    """Return (past, future): 10 and 30 frame numbers, kept within 0..T-1."""
    Tp = [max(0,t-i) for i in range(9,-1,-1)]
    Tf = [min(T-1, t+i) for i in range(1,31)]
    return Tp, Tf


def pick_points(obj: np.ndarray, rng) -> np.ndarray:
    """(T,700,3) -> 500 point numbers, the same for the whole episode."""
    valid = np.isfinite(obj).all(axis=2)    
    good = valid.all(axis=0)                
    numbers = np.where(good)[0]             
    return rng.choice(numbers, N_POINTS, replace=len(numbers) < N_POINTS)


def make_samples(episodes: dict, return_t: bool = False):
    tips_in, obj_in, target, ep_ids = [], [], [], []
    times = []                              # frame t of each sample (only returned with return_t=True)
    rng = np.random.default_rng(0)          # fixed seed: same choice every run
    for i, e in episodes.items():
        points = pick_points(e["obj"], rng)
        for t in range(len(e["tips"])):
            past, future = window_indices(t, len(e["tips"]))
            x = e["tips"][past]                 # (10,5,3)
            y = e["tips"][future]               # (30,5,3)
            o = e["obj"][past][:, points]       # (10,500,3)

            if not np.isfinite(x).all() or not np.isfinite(y).all():
                continue
            tips_in.append(x)
            obj_in.append(o)
            target.append(y)
            ep_ids.append(i)
            times.append(t)

    out = (tips_in, obj_in, target, ep_ids) + ((times,) if return_t else ())
    return tuple(np.stack(a) for a in out)


if __name__ == "__main__":
    tips_in, obj_in, target, ep_ids = make_samples(load_aligned())
    print(tips_in.shape, obj_in.shape, target.shape, ep_ids.shape)
    assert np.isfinite(obj_in).all(), "NaN left in object points"