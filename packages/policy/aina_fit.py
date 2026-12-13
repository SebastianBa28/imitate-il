"""Train AINA's network (aina_model.py) with AINA's training recipe, on our data.

What is AINA's, from their repo (cfgs/train.yaml, cfgs/dataset/sequential_points.yaml,
aina/dataset/sequential_points.py, aina/learning/point_policy/pp_learner.py, aina/training/workspace.py):
  - input: 500 object points first, hand points last, (B, 10, 503, 3); predicts all 503 tokens x 30 steps
  - loss: MSE with reduction "sum", only on the hand tokens (supervise_object_points: False)
  - AdamW, lr 1e-4, weight decay 1e-4, batch 32, seed 5, 1001 epochs (we run EPOCHS)
  - mean/std normalization per axis over all object + hand points; inputs AND targets normalized
  - augmentation (same for input and target): yaw +-30 deg about the centroid of the first frame,
    shift +-30 cm (z clamped to +-5 cm), no scaling; Gaussian noise on the input hand (1.5 cm,
    one offset per time step for all hand points) and on the input objects (10 cm on ~5% of the numbers)
  - test every 10 epochs, keep the best (aina_best.pt, lowest val_cm: trajectory only) and the last (aina_last.pt)

What is ours, on purpose:
  - 3 hand points (wrist, index knuckle, pinky knuckle; dataset.HAND) instead of AINA's 5 fingertips
  - a grasp flag: aina_model's grasp head predicts, for each of the 30 future steps, whether the hand is closed
    (dataset observation.grasp); loss = trajectory loss + GRASP_WEIGHT * binary cross-entropy (sum)
  - the hand's grasp state as an input (GRASP_INPUT): the flag at the current frame, as a learned vector added to
    the hand tokens; hidden ("unknown") for GRASP_INPUT_DROP of the training samples, so the model can't just
    copy it. At deployment: the robot's own grip state (closing started = 1)
  - a done flag (DONE_HEAD): a second head like the grasp head, 1 for the future steps at or past the demo's last
    frame; loss + DONE_WEIGHT * binary cross-entropy (sum). DONE_PAD extra training samples per episode continue
    its last frame (hand and objects at rest, all flags done), so the model learns to stay there
  - lag (LAG_MAX): the robot arm trails its command (measured: ~0.4-0.5 s, stops ~8 mm short), so at deployment
    the policy sees a hand that is behind where the plan meant it to be. Training copies that: each sample's
    observation (hand and objects) is d frames old, d random in 0..LAG_MAX, while the target, the flags and the
    grasp state stay those of the present; LAG_OFFSET also shifts the whole hand history by one random offset.
    The objects are stale too because a carried cube trails with the hand (a resting one doesn't move anyway).
    Validation is not lagged; val_cm_lag is the same error with the observation LAG_MAX frames old
  - LOSS: the trajectory loss, summed over the hand tokens like AINA's: "mse" (AINA's), "l1" or "huber"
  - object labels (OBJECT_IDS): a learned cube / box vector added to each object point's token
    (aina_model.AinaPolicy(object_ids)); the points are in dataset order, cube first, box after
  - our data, train/validation split from dataset.py
    (VAL; training: all other episodes;
    AINA's default config tests on its training folders)
  - validation without augmentation or noise (AINA's test set gets both), reported in cm
  - stats from the training episodes only (AINA: all folders)
  - the target's rotation centre uses the objects at the last input frame + the hand at the first target
    frame (AINA: the objects at the first target frame, which we don't load; 0.1 s apart)
"""
import time
from pathlib import Path

import numpy as np
import torch
import wandb

from aina_model import GRASP_UNKNOWN, AinaPolicy
from dataset import HAND, VAL, WANDB_ENTITY, WANDB_PROJECT, load_aligned, make_samples, split
from load_dataset import OBJECT_ID, REPO_ID, REVISION
from metrics import Context

RUN_DIR = "grasp_in_done_lag"   # checkpoints go to policies/<RUN_DIR>/ ("" = policies/ itself): one folder per run,
                            # so runs don't overwrite each other's aina_best.pt
OUT = Path(__file__).parent / "policies" / RUN_DIR
EPOCHS = 300           # AINA's cfgs/train.yaml says 1001 (the paper: 2000); our 1000-epoch runs had their best
                       # validation error by epoch 40-130 and stayed flat after
RUN_NAME = "aina-fp wrist3 + grasp, grasp state in + done flag + lag 0-0.5 s, no object ids, L1, 300 ep"   # name in wandb
SNAPSHOT_EVERY = 50    # also keep aina_ep<N>.pt, to pick a checkpoint by the val/ metrics later
BATCH = 32             # batch_size
LR = 1e-4              # optimizer.lr
WEIGHT_DECAY = 1e-4    # optimizer.weight_decay
TEST_EVERY = 10        # workspace.py: test_epoch every 10 epochs
METRICS_EVERY = 10     # validation metrics (metrics.py) to wandb as val/...
SEED = 5               # seed
OBJECT_IDS = False     # ours: label each object point cube / box (False: no labels, as in AINA)
LOSS = "l1"            # ours: trajectory loss, "mse" (AINA's: squared error), "l1" (absolute error) or "huber"
HUBER_BETA = 0.1       # huber only: squared below this error (normalized units), absolute above
GRASP_WEIGHT = 20.0    # ours: BCE (sum over 30 flags) weight. mse: 9 = 270 / 30, so the 30 flags weigh as much as the
                       # 270 trajectory numbers (3 points x 30 steps x 3) of a sample. l1: an absolute error is larger
                       # than its square (measured: 1.1x early in training, 3.2x at low error), so 20 keeps about
                       # the same grasp share as mse with 9; check train_traj_loss vs train_grasp_loss in wandb
GRASP_INPUT = True     # ours: tell the model whether the hand is closed now (dataset grasp flag at frame t)
GRASP_INPUT_DROP = 0.3 # share of training samples where that state is hidden (GRASP_UNKNOWN)
DONE_HEAD = True       # ours: also predict a done flag for each future step
DONE_WEIGHT = GRASP_WEIGHT   # BCE (sum over 30 flags) weight of the done flag, as for the grasp flag
DONE_PAD = 10          # extra training samples per episode after its last frame (0 = none); DONE_HEAD only
LAG_MAX = 5            # ours: train on observations up to this many frames (0.1 s each) old; 0 = off
LAG_OFFSET = 0.01      # m, LAG_MAX > 0 only: std of one random offset per sample on the whole hand history
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")   # TF32: faster matmuls, nearly the same accuracy


def to_torch(*arrays):
    return [torch.from_numpy(a).float().to(device) for a in arrays]


def compute_stats(episodes, ids):
    """calculate_stats(mean_std_norm=True): per-axis mean and std over every object and hand point (HAND only)."""
    pts = [np.concatenate([episodes[i]["obj"].reshape(-1, 3), episodes[i]["tips"][:, HAND].reshape(-1, 3)])
           for i in ids]
    pts = np.concatenate(pts)
    pts = pts[np.isfinite(pts).all(1)]
    return pts.mean(axis=0), pts.std(axis=0)


def add_gaussian_noise(points, guassian_limit, noise_portion):
    """_add_gaussian_noise: one offset per sample and time step, the same for all points;
    then only a random noise_portion of the numbers keeps it."""
    B, T = points.shape[:2]
    noise = torch.randn(B, T, 1, 3, device=device) * guassian_limit
    points_with_noise = points + noise
    keep_clean = torch.rand(points.shape, device=device) > noise_portion
    return torch.where(keep_clean, points, points_with_noise)


def augment(inp, out):
    """_augment_points + augment_points(z_rotation_type="centered"), batched.
    inp (B,10,503,3), out (B,30,503,3) with the hand last; one transform per sample for both."""
    B = inp.shape[0]
    t = (torch.rand(B, 3, device=device) * 2 - 1) * 0.3
    t[:, 2] = t[:, 2].clamp(-0.05, 0.05)
    a = (torch.rand(B, device=device) * 2 - 1) * np.pi / 6
    R = torch.zeros(B, 3, 3, device=device)
    R[:, 0, 0], R[:, 0, 1] = torch.cos(a), -torch.sin(a)
    R[:, 1, 0], R[:, 1, 1] = torch.sin(a), torch.cos(a)
    R[:, 2, 2] = 1

    def tf(points):
        centroid = points[:, 0].mean(dim=1)[:, None, None, :]   # mean of all points at the first frame
        return (points - centroid) @ R.transpose(1, 2)[:, None] + centroid + t[:, None, None, :]

    return tf(inp), tf(out)


def make_batch(x, o, y, mean, std, train):
    """Our samples -> AINA's (input, output) layout, normalized.
    Output tokens: objects (only used for the rotation centre, never in the loss) + hand future."""
    if train:
        x = add_gaussian_noise(x, guassian_limit=0.015, noise_portion=1)   # gaussian_noise_to_hand
        o = add_gaussian_noise(o, guassian_limit=0.1, noise_portion=0.05)  # gaussian_noise
    inp = torch.cat([o, x], dim=2)                                         # (B,10,503,3)
    out_obj = o[:, -1:].expand(-1, y.shape[1], -1, -1)                     # see "What is ours" above
    out = torch.cat([out_obj, y], dim=2)                                   # (B,30,503,3)
    if train:
        inp, out = augment(inp, out)
    return (inp - mean) / std, (out - mean) / std


def trajectory_loss(pred, target):
    """Summed over all numbers, like AINA's MSELoss(reduction="sum") with the hand mask (LOSS picks the error)."""
    if LOSS == "mse":
        return ((pred - target) ** 2).sum()
    if LOSS == "l1":
        return (pred - target).abs().sum()
    if LOSS == "huber":
        return torch.nn.functional.smooth_l1_loss(pred, target, reduction="sum", beta=HUBER_BETA)
    raise ValueError(f"LOSS {LOSS!r}: use mse, l1 or huber")


def hand_target(out, n_hand):
    """(B,30,503,3) -> the loss target of the hand tokens, (B, n_hand, 90) like pred_action[:, -n_hand:]."""
    B = out.shape[0]
    return out[:, :, -n_hand:].permute(0, 2, 1, 3).reshape(B, n_hand, -1)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    episodes = load_aligned()
    S = make_samples(episodes)
    tr, va = split(S["ep"])     # VAL and FIRST_TRAIN live in dataset.py
    keys = ("hand", "obj", "target", "grasp", "done", "grasp_now")
    # training samples: with the episodes' last frame continued (DONE_PAD) and LAG_MAX more future frames;
    # both are training only, never in the metrics (with 0 and 0 these are S's training rows)
    ids = sorted(set(S["ep"][tr]))
    P = make_samples({i: episodes[i] for i in ids}, pad=DONE_PAD if DONE_HEAD else 0, extra=LAG_MAX)
    n_pad = int((P["t"] >= np.array([len(episodes[i]["grasp"]) for i in P["ep"]])).sum())
    tr_x, tr_o, tr_y, tr_g, tr_d, tr_s = to_torch(*(P[k] for k in keys))
    del P
    va_x, va_o, va_y, va_g, va_s = to_torch(*(S[k][va] for k in ("hand", "obj", "target", "grasp", "grasp_now")))
    if LAG_MAX:     # validation with the observation LAG_MAX frames old: the target starts that much later
        L = make_samples({i: episodes[i] for i in sorted(set(S["ep"][va]))}, extra=LAG_MAX)
        lag_x, lag_o, lag_y = to_torch(L["hand"], L["obj"], L["target"][:, LAG_MAX:])
        lag_s = torch.from_numpy(L["grasp"][:, LAG_MAX - 1]).long().to(device)   # the grasp state now, not then
        del L
    tr_s, va_s = tr_s.long(), va_s.long()
    n, n_hand = len(tr_x), S["hand"].shape[2]
    print(f"device {device}, train {n} ({n_pad} of them after an episode's end), val {len(va_x)}, hand points {n_hand}")

    mean, std = to_torch(*compute_stats(episodes, sorted(set(S["ep"][tr]))))
    print(f"mean {mean.tolist()}  std {std.tolist()}")
    ctx = Context(episodes, S, va, tr)

    object_ids = OBJECT_ID if OBJECT_IDS else None
    model = AinaPolicy(object_ids, grasp_input=GRASP_INPUT, done_head=DONE_HEAD).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    bce = torch.nn.BCEWithLogitsLoss(reduction="sum")
    best, start = float("inf"), time.time()

    OUT.mkdir(parents=True, exist_ok=True)
    wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name=RUN_NAME,
               config={"arch": "aina", "dataset": f"{REPO_ID}@{REVISION}", "hand": HAND,
                       "grasp_weight": GRASP_WEIGHT, "object_ids": OBJECT_IDS, "loss": LOSS, "run_dir": RUN_DIR,
                       "grasp_input": GRASP_INPUT, "grasp_input_drop": GRASP_INPUT_DROP, "done_head": DONE_HEAD,
                       "done_weight": DONE_WEIGHT, "done_pad": DONE_PAD, "pad_samples": n_pad,
                       "lag_max": LAG_MAX, "lag_offset": LAG_OFFSET, "epochs": EPOCHS, "batch": BATCH, "lr": LR,
                       "weight_decay": WEIGHT_DECAY, "val": sorted(VAL), "seed": SEED,
                       "train_samples": n, "val_samples": len(va_x),
                       "normalize": True, "augment": "aina_code"})

    def save(name):
        torch.save({"model": model.state_dict(), "mean": mean.cpu(), "std": std.cpu(),
                    "object_ids": None if object_ids is None else torch.as_tensor(object_ids),
                    "grasp_input": GRASP_INPUT, "done_head": DONE_HEAD}, OUT / name)

    def validate(known, x=va_x, o=va_o, y=va_y, s=va_s):
        """Validation predictions in metres. known: the model gets the true grasp state (else unknown)."""
        preds, probs, dones = [], [], []
        for k in range(0, len(x), 64):
            inp, _ = make_batch(x[k:k + 64], o[k:k + 64], y[k:k + 64], mean, std, train=False)
            traj, p, d = model.predict_action(inp, s[k:k + 64] if known and GRASP_INPUT else None)
            preds.append(traj * std + mean)                # back to metres, (b,30,n_hand,3)
            probs.append(p)
            dones.append(d)
        return torch.cat(preds), torch.cat(probs), torch.cat(dones) if DONE_HEAD else None

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(n, device=device)
        total, sq, gl, tl, dl = (torch.zeros((), device=device) for _ in range(5))
        for k in range(0, n, BATCH):
            idx = order[k:k + BATCH]
            x, y, g, dn, now = tr_x[idx], tr_y[idx], tr_g[idx], tr_d[idx], tr_s[idx]
            if LAG_MAX:     # the observation is lag frames old: the present is lag frames into its future
                lag = torch.randint(0, LAG_MAX + 1, (len(idx),), device=device)
                rows = torch.arange(len(idx), device=device)[:, None]
                now = torch.where(lag > 0, g[rows[:, 0], (lag - 1).clamp(min=0)].long(), now)   # grasp state now
                steps = lag[:, None] + torch.arange(30, device=device)
                y, g, dn = y[rows, steps], g[rows, steps], dn[rows, steps]
                x = x + torch.randn(len(idx), 1, 1, 3, device=device) * LAG_OFFSET
            inp, out = make_batch(x, tr_o[idx], y, mean, std, train=True)
            state = None
            if GRASP_INPUT:
                hide = torch.rand(len(idx), device=device) < GRASP_INPUT_DROP
                state = torch.where(hide, GRASP_UNKNOWN, now.long())
            pred, logits, done_logits = model(inp, grasp_state=state)
            pred = pred[:, -n_hand:]                                # hand tokens, (B, n_hand, 90)
            traj_loss = trajectory_loss(pred, hand_target(out, n_hand))
            grasp_loss = bce(logits, g)                            # flags are not moved by the augmentation
            loss = traj_loss + GRASP_WEIGHT * grasp_loss
            if DONE_HEAD:
                done_loss = bce(done_logits, dn)
                loss = loss + DONE_WEIGHT * done_loss
                dl += done_loss.detach()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach()
            gl += grasp_loss.detach()
            tl += traj_loss.detach()
            sq += (((pred.detach() - hand_target(out, n_hand)).reshape(-1, 3) * std) ** 2).sum()  # metres^2
        train_cm = 100 * np.sqrt(sq.item() / (n * n_hand * 30 * 3))
        log = {"train_cm": train_cm, "train_loss": total.item() / -(-n // BATCH),
               "train_grasp_bce": gl.item() / (n * 30),
               "train_traj_loss": tl.item() / -(-n // BATCH),                  # per batch, as in the total loss
               "train_grasp_loss": GRASP_WEIGHT * gl.item() / -(-n // BATCH)}  # weighted, per batch
        if DONE_HEAD:
            log.update({"train_done_bce": dl.item() / (n * 30), "train_done_loss": DONE_WEIGHT * dl.item() / -(-n // BATCH)})

        if epoch % TEST_EVERY == 0:
            model.eval()
            with torch.no_grad():
                pred, prob, done = validate(known=True)
                val = ((pred - va_y) ** 2).mean().item()
                val_acc = ((prob > 0.5).float() == va_g).float().mean().item()
                if GRASP_INPUT:     # the same with the grasp state hidden: how much the model leans on it
                    pred_h, prob_h, _ = validate(known=False)
                    log.update({"val_cm_hidden_state": 100 * ((pred_h - va_y) ** 2).mean().sqrt().item(),
                                "val_grasp_acc_hidden_state": ((prob_h > 0.5).float() == va_g).float().mean().item()})
                if LAG_MAX:
                    pred_l, _, _ = validate(True, lag_x, lag_o, lag_y, lag_s)
                    log["val_cm_lag"] = 100 * ((pred_l - lag_y) ** 2).mean().sqrt().item()
            if val < best:
                best = val
                save("aina_best.pt")
            log.update({"val_cm": 100 * np.sqrt(val), "best_val_cm": 100 * np.sqrt(best), "val_grasp_acc": val_acc})
            if epoch % METRICS_EVERY == 0:
                log.update({f"val/{k}": v for k, v in
                            ctx.evaluate(pred.cpu().numpy(), prob.cpu().numpy(),
                                         None if done is None else done.cpu().numpy()).items()})
            print(f"epoch {epoch:4d}  train {train_cm:6.2f} cm  val {100 * np.sqrt(val):6.2f} cm  "
                  f"best {100 * np.sqrt(best):6.2f} cm  grasp acc {val_acc:.3f}  ({time.time() - start:.0f} s)")
        wandb.log(log, step=epoch)
        save("aina_last.pt")
        if epoch % SNAPSHOT_EVERY == 0:
            save(f"aina_ep{epoch}.pt")
    wandb.finish()


if __name__ == "__main__":
    main()
