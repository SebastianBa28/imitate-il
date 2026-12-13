import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "data"))

from load_dataset import clean, load_table, prepare_arrays, split_episodes

T_IN, T_OUT, N_POINTS = 10, 30, 500
HAND = [5, 6, 7]       # the policy's hand points, of the 8 loaded: wrist, index knuckle, pinky knuckle
PHASE_NAMES = {-1: "none", 0: "approach", 1: "closing", 2: "holding", 3: "opening", 4: "retreat"}   # dataset "phase"

# --- data settings shared by aina_fit.py, evaluate.py, log_eval.py ---
VAL = set(range(5, 281, 10))   # held out: every 10th episode (28 of 281), spread over all recording sessions
FIRST_TRAIN = 0        # aina-fp has no recovery demos: every episode not in VAL is trained on
WANDB_ENTITY, WANDB_PROJECT = "oscarlovato1607-eth-zurich", "imitate-aria"   # where runs are logged
BELOW_TABLE = -0.03    # m: an episode is cut where a hand point first goes this far below the table


def cut_below_table(e: dict) -> dict:
    """End the episode where the hand first goes below the table (hand pulled off the table edge)."""
    low = np.where(np.nanmin(e["tips"][..., 2], axis=1) < BELOW_TABLE)[0]
    return {k: v[:low[0]] for k, v in e.items()} if len(low) else e


def load_aligned() -> dict:
    """Cleaned episodes (the dataset is already in the robot frame), each cut where the hand goes below the table."""
    raw = clean(split_episodes(*prepare_arrays(load_table())))
    return {i: cut_below_table(e) for i, e in raw.items()}


def split(ep: np.ndarray):
    """Sample episode numbers -> (train, val) masks."""
    va = np.isin(ep, list(VAL))
    return ~va & (ep >= FIRST_TRAIN), va


def window_indices(t: int, T: int, extra: int = 0):
    """Return (past, future): 10 and 30 + extra frame numbers, kept within 0..T-1 (t may lie past the end: see pad)."""
    Tp = [min(T-1, max(0,t-i)) for i in range(9,-1,-1)]
    Tf = [min(T-1, t+i) for i in range(1,31+extra)]
    return Tp, Tf


def all_points(obj: np.ndarray) -> bool:
    """True if every one of the N_POINTS slots has a position in every frame (after load_dataset's fill).
    Samples then use all slots in dataset order: cube first, box after (load_dataset.OBJECT_ID), so the
    policy's object tokens line up with their cube / box labels."""
    assert obj.shape[1] == N_POINTS, f"dataset has {obj.shape[1]} object points, the policy takes {N_POINTS}"
    return bool(np.isfinite(obj).all())


def make_samples(episodes: dict, pad: int = 0, extra: int = 0) -> dict:
    """One sample per frame t whose 10 past and 30 future frames have a tracked hand and a grasp label.
    pad > 0 adds that many samples per episode after its last frame, as if the last frame went on (hand and
    objects at rest, done = 1): their t is >= the episode's length. Training only (aina_fit.DONE_PAD); the
    metrics use pad = 0.
    extra > 0 makes target, grasp and done that many frames longer (t+1 .. t+30+extra), for training on a stale
    observation (aina_fit.LAG_MAX): the trainer then picks 30 of them. The metrics use extra = 0.
    Returns a dict of arrays (n = number of samples):
      hand (n,10,3,3)    the HAND points, past 10 frames (t-9 .. t)
      obj (n,10,500,3)   object points, same frames, in dataset slot order (cube 0-199, box 200-499)
      target (n,30,3,3)  the HAND points, next 30 frames (t+1 .. t+30, the last frame repeats at the end)
      grasp (n,30)       grasp flag of those 30 frames (1 = hand closed)
      grasp_now (n,)     grasp flag at t
      done (n,30)        1 for the future frames at or past the episode's last frame (every demo ends with the
                         cube in the box and the hand at rest), else 0
      phase (n,)         dataset phase at t (PHASE_NAMES)
      ep (n,), t (n,)    episode and frame of t"""
    out = {k: [] for k in ("hand", "obj", "target", "grasp", "grasp_now", "done", "phase", "ep", "t")}
    for i, e in episodes.items():
        if not all_points(e["obj"]):
            print(f"episode {i}: an object is never seen, skipped")
            continue
        hand = e["tips"][:, HAND]
        T = len(hand)
        for t in range(T + pad):
            past, future = window_indices(t, T, extra)
            now = min(t, T - 1)
            x, y, g = hand[past], hand[future], e["grasp"][future]
            if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(g).all()
                    and np.isfinite(e["grasp"][now])):
                continue
            done = (t + np.arange(1, T_OUT + extra + 1) >= T - 1).astype(np.float32)
            for k, v in (("hand", x), ("obj", e["obj"][past]), ("target", y), ("grasp", g),
                         ("grasp_now", e["grasp"][now]), ("done", done), ("phase", e["phase"][now]),
                         ("ep", i), ("t", t)):
                out[k].append(v)
    S = {k: np.stack(v) for k, v in out.items()}
    for k in ("hand", "obj", "target", "grasp", "grasp_now", "done"):
        S[k] = S[k].astype(np.float32)
    return S


if __name__ == "__main__":
    S = make_samples(load_aligned())
    print({k: v.shape for k, v in S.items()})
    print("grasp=1 share: now", S["grasp_now"].mean().round(3), "| future", S["grasp"].mean().round(3),
          "| done share:", S["done"].mean().round(3))
    assert np.isfinite(S["obj"]).all(), "NaN left in object points"
