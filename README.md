# imitate-il

Policy training for imitate_aria: predict future right-hand keypoints from the hand history and tracked 3D object
points, trained on the LeRobot dataset built by `imitate-data` (Aria glasses + in-scene demos).

Two models:
- **ours** (`packages/policy/model.py`, trained with `train.py`)
- **AINA's network** (`packages/policy/aina_model.py`, trained with `aina_fit.py`; arXiv 2511.16661)

## Setup

```bash
uv sync      # Python 3.12, CUDA 12.8 torch
uv run wandb login
```

## Data

`packages/data/load_dataset.py` downloads the dataset from the Hub (`REPO_ID = SebastianBa28/imitate-aria`) at a
pinned `REVISION`. The object-point slots (`CUBE`, `TRAY`) and `N_HAND` there must match the dataset's
`meta/objects.json`; check them whenever you move to a new dataset revision.

```bash
uv run python packages/data/load_dataset.py     # download + export one episode
uv run python packages/policy/dataset.py        # build and check the training samples
```

## Train and evaluate

Settings are constants at the top of each script (epochs, augmentation, normalisation, run name).

```bash
uv run python packages/policy/train.py          # ours
uv run python packages/policy/aina_fit.py       # AINA
uv run python packages/policy/evaluate.py       # plots / animations of predictions
uv run python packages/policy/log_eval.py       # evaluation metrics to wandb
```

Checkpoints and stats go to `packages/policy/policies/` (gitignored weights).

Split out of the `imitate_aria` repo (branch `imitation_learning`) with its history; the `imitation_learning_force`
and `imitation-learning-5-fingertips` variants stay there.
