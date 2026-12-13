"""Load the aina-fp dataset (RWR-Imitate/aina-fp) and clean its episodes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO_ID = "RWR-Imitate/aina-fp"
REVISION = "d7b7ee0c76"   # Dec 12: 281 episodes (Dec 10/11 demos), robot frame, FoundationPose objects, grasp labels
FPS = 10
# object point layout, from the dataset's meta/objects.json
CUBE = slice(0, 200)     # "rubiks cube": points 0 to 199
BOX = slice(200, 500)    # "cardboard box": points 200 to 499
OBJECT_ID = np.repeat([0, 1], [CUBE.stop - CUBE.start, BOX.stop - BOX.start])   # per point slot: 0 cube, 1 box
MAX_GAP = 5   # gaps shorter than this many frames get filled
N_HAND = 8



def load_table() -> pa.Table:
    root = Path(snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION,
                                  allow_patterns=["meta/*", "data/*"]))
    ids = json.loads((root / "meta" / "objects.json").read_text())["point_object_id"]
    assert np.array_equal(ids, OBJECT_ID), "CUBE / BOX slots don't match meta/objects.json: update them"
    files = sorted(root.glob("data/**/*.parquet"))
    tables = [pq.read_table(f) for f in files]
    new = [t for t in tables
           if t.schema.field("observation.state").type.list_size == 3 * N_HAND]
    print(f"files: {len(tables)}, new format: {len(new)}")
    return pa.concat_tables(new)


def col(table: pa.Table, name: str) -> np.ndarray:
    return np.asarray(table[name].to_pylist(), dtype=np.float32)


def inspect(table: pa.Table) -> None:
    print("rows:", table.num_rows)
    for name in table.column_names:
        print(f"{name:35s} {col(table, name).shape}")
    print("first state:\n", col(table, "observation.state")[0].reshape(N_HAND, 3))


def prepare_arrays(table: pa.Table):
    """Separate the columns, set invalid values to np.nan, reshape the hand to (n, 8, 3) points.
    grasp: observation.grasp (1 while the fingers are closed), phase: 0 approach, 1 closing, 2 holding,
    3 opening, 4 retreat (-1 none); both from imitate-data aina/grasp.py."""
    ep = col(table, "episode_index").astype(int)       # (637,)
    frame = col(table, "frame_index").astype(int)      # (637,)

    tips = col(table, "observation.state").reshape(-1, N_HAND, 3)
    tips_ok = col(table, "observation.state_valid") > 0.5       # True/False

    obj = col(table, "observation.object_points")               # (n, 500, 3)
    obj_ok = col(table, "observation.object_points_valid") > 0.5

    grasp = col(table, "observation.grasp").reshape(-1)
    grasp[col(table, "grasp_valid").reshape(-1) < 0.5] = np.nan
    phase = col(table, "phase").reshape(-1).astype(int)

    tips[~tips_ok] = np.nan
    obj[~obj_ok] = np.nan

    return ep, frame, tips, obj, grasp, phase

def split_episodes(ep, frame, tips, obj, grasp, phase) -> dict:
    '''Return {episode: {"tips": (Ti,8,3), "obj": (Ti,500,3), "grasp": (Ti,), "phase": (Ti,)}}.'''
    data = {}
    for e in np.unique(ep):                      
        rows = np.where(ep == e)[0]              
        rows = rows[np.argsort(frame[rows])]     
        data[int(e)] = {"tips": tips[rows], "obj": obj[rows], "grasp": grasp[rows], "phase": phase[rows]}
    return data

def first_stable(obj: np.ndarray) -> int:
    """First frame to keep: right after the last blank frame among the first 5."""
    count = np.isfinite(obj).all(axis=2).sum(axis=1)    # valid points per frame
    empty = np.where(count[:5] == 0)[0]                 # blank frame numbers
    return empty[-1] + 1 if len(empty) else 0           # [-1] = the last one


def clean(episodes: dict) -> dict:
    out = {}
    for i, e in episodes.items():
        start = first_stable(e["obj"])                  # different per episode
        out[i] = {k: v[start:] for k, v in e.items()}
        out[i]["tips"] = fill_short_gaps(out[i]["tips"])
        out[i]["obj"] = fill_objects(out[i]["obj"])
    return out


def report(episodes: dict) -> None:
    """Print one line per episode and flag bad tracking."""
    print("ep  frames  hand%  far%  high%  verdict")
    for i, e in episodes.items():
        tips, obj = e["tips"], e["obj"]
        hand_ok = np.isfinite(tips).all(axis=(1, 2))

        start = first_stable(obj)
        # wrong object: points far from, or well above, the hand
        pts = obj[start][np.isfinite(obj[start]).all(axis=1)]
        hand = tips[hand_ok].reshape(-1, 3)
        far = high = 1.0
        if len(pts) and len(hand):
            dist = np.linalg.norm(pts[:, None] - hand[None], axis=2).min(axis=1)
            far = (dist > 0.50).mean()
            high = (pts[:, 2] > np.median(hand[:, 2]) + 0.25).mean()

        flags = []
        if far > 0.2 or high > 0.1:
            flags.append("WRONG OBJECT?")
        if hand_ok.mean() < 0.8:
            flags.append("hand gaps")
        if start > 0:
            flags.append(f"trim to {start}")

        print(f"{i:>2}  {len(tips):>6}  {100*hand_ok.mean():>5.0f}  {100*far:>4.0f}  "
              f"{100*high:>5.0f}  {', '.join(flags) or 'OK'}")

def forward_fill(obj):
    """Replace missing points with their last valid position."""
    obj = obj.copy()
    for t in range(1, len(obj)):
        gap = ~np.isfinite(obj[t]).all(axis=1)
        obj[t][gap] = obj[t - 1][gap]
    return obj

def fill_objects(obj):
    """Fill every object gap: forward from the last valid frame, then the frames before an object is first seen
    backward from that first frame (objects rest until the hand reaches them). An object's points are valid
    all together or not at all in a frame."""
    return forward_fill(forward_fill(obj)[::-1])[::-1]

def fill_short_gaps(tips: np.ndarray) -> np.ndarray:
    """(T,5,3) -> same, short hand gaps filled with a straight line."""
    tips = tips.copy()
    ok = np.isfinite(tips).all(axis=(1, 2))   # mask: (T,) True where the hand is valid
    T = len(tips)
    t = 0
    while t < T:
        if ok[t]:
            t += 1
            continue
        start = t                             # first NaN frame
        while t < T and not ok[t]:            # count the NaN frames
            t += 1
        end = t                               # first valid frame after the gap
        length = end - start
        # interpolate only if short and there is a valid frame on both sides
        if length < MAX_GAP and start > 0 and end < T:
            before, after = tips[start - 1], tips[end]
            for k in range(start, end):
                w = (k - start + 1) / (length + 1)    # 0 = before, 1 = after
                tips[k] = (1 - w) * before + w * after
    return tips



def main() -> None:
    inspect(load_table()) 
    episodes = split_episodes(*prepare_arrays(load_table()))
    episodes = clean(episodes) 


    total = sum(len(e["tips"]) for e in episodes.values())
    print("kept:", sorted(episodes), "frames:", total)


if __name__ == "__main__":
    main()