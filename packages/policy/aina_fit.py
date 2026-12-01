"""Train AINA's network (aina_model.py) with AINA's training recipe, on our data.

What is AINA's, from their repo (cfgs/train.yaml, cfgs/dataset/sequential_points.yaml,
aina/dataset/sequential_points.py, aina/learning/point_policy/pp_learner.py, aina/training/workspace.py):
  - input: 500 object points first, hand points last, (B, 10, 508, 3); predicts all 508 tokens x 30 steps
  - loss: MSE with reduction "sum", only on the hand tokens (supervise_object_points: False)
  - AdamW, lr 1e-4, weight decay 1e-4, batch 32, seed 5, 1001 epochs
  - mean/std normalization per axis over all object + hand points; inputs AND targets normalized
  - augmentation (same for input and target): yaw +-30 deg about the centroid of the first frame,
    shift +-30 cm (z clamped to +-5 cm), no scaling; Gaussian noise on the input hand (1.5 cm,
    one offset per time step for all hand points) and on the input objects (10 cm on ~5% of the numbers)
  - test every 10 epochs, keep the best (aina_best.pt) and the last (aina_last.pt)

What is ours, on purpose:
  - our data, our 8 hand points, same samples and same train/validation split as train.py
    (VAL in dataset.py; training: all other episodes except the recovery demos 0 and 1),
    so the two runs can be compared (AINA's default config tests on its training folders)
  - validation without augmentation or noise (AINA's test set gets both), reported in cm like train.py
  - stats from the training episodes only (AINA: all folders)
  - the target's rotation centre uses the objects at the last input frame + the hand at the first target
    frame (AINA: the objects at the first target frame, which we don't load; 0.1 s apart)
"""
import time
from pathlib import Path

import numpy as np
import torch
import wandb

from aina_model import AinaPolicy
from dataset import VAL, load_aligned, make_samples, split
from metrics import Context

OUT = Path(__file__).parent / "policies"
EPOCHS = 2000          # paper value (AINA's cfgs/train.yaml says 1001)
RUN_NAME = "54 episodes ainas models"   # name in wandb
SNAPSHOT_EVERY = 100   # also keep aina_ep<N>.pt, to pick a checkpoint by the val/ metrics later
BATCH = 32             # batch_size
LR = 1e-4              # optimizer.lr
WEIGHT_DECAY = 1e-4    # optimizer.weight_decay
TEST_EVERY = 10        # workspace.py: test_epoch every 10 epochs
METRICS_EVERY = 10     # validation metrics (metrics.py) to wandb as val/..., same as train.py
SEED = 5               # seed
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")   # TF32, as in train.py


def to_torch(*arrays):
    return [torch.from_numpy(a).float().to(device) for a in arrays]


def compute_stats(episodes, ids):
    """calculate_stats(mean_std_norm=True): per-axis mean and std over every object and hand point."""
    pts = [np.concatenate([episodes[i]["obj"].reshape(-1, 3), episodes[i]["tips"].reshape(-1, 3)])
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
    inp (B,10,508,3), out (B,30,508,3) with the hand last; one transform per sample for both."""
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
    inp = torch.cat([o, x], dim=2)                                         # (B,10,508,3)
    out_obj = o[:, -1:].expand(-1, y.shape[1], -1, -1)                     # see "What is ours" above
    out = torch.cat([out_obj, y], dim=2)                                   # (B,30,508,3)
    if train:
        inp, out = augment(inp, out)
    return (inp - mean) / std, (out - mean) / std


def hand_target(out, n_hand):
    """(B,30,508,3) -> the loss target of the hand tokens, (B, n_hand, 90) like pred_action[:, -n_hand:]."""
    B = out.shape[0]
    return out[:, :, -n_hand:].permute(0, 2, 1, 3).reshape(B, n_hand, -1)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    episodes = load_aligned()
    tips, obj, target, ep, t = make_samples(episodes, return_t=True)
    tr, va = split(ep)     # VAL and FIRST_TRAIN live in dataset.py, same as train.py
    tr_x, tr_o, tr_y = to_torch(tips[tr], obj[tr], target[tr])
    va_x, va_o, va_y = to_torch(tips[va], obj[va], target[va])
    n, n_hand = len(tr_x), tips.shape[2]
    print(f"device {device}, train {n}, val {len(va_x)}")

    mean, std = to_torch(*compute_stats(episodes, sorted(set(ep[tr]))))
    print(f"mean {mean.tolist()}  std {std.tolist()}")
    ctx = Context(episodes, tips, obj, target, ep, t, va, tr)

    model = AinaPolicy().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best, start = float("inf"), time.time()

    wandb.init(project="imitate-aria", name=RUN_NAME,
               config={"arch": "aina", "epochs": EPOCHS, "batch": BATCH, "lr": LR,
                       "weight_decay": WEIGHT_DECAY, "val": sorted(VAL), "seed": SEED,
                       "train_samples": n, "val_samples": len(va_x),
                       "normalize": True, "augment": "aina_code"})

    def save(name):
        torch.save({"model": model.state_dict(), "mean": mean.cpu(), "std": std.cpu()}, OUT / name)

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(n, device=device)
        total, sq = torch.zeros((), device=device), torch.zeros((), device=device)
        for k in range(0, n, BATCH):
            idx = order[k:k + BATCH]
            inp, out = make_batch(tr_x[idx], tr_o[idx], tr_y[idx], mean, std, train=True)
            pred = model(inp)[:, -n_hand:]                     # hand tokens, (B, n_hand, 90)
            loss = ((pred - hand_target(out, n_hand)) ** 2).sum()   # MSELoss(reduction="sum") with the mask
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach()
            sq += (((pred.detach() - hand_target(out, n_hand)).reshape(-1, 3) * std) ** 2).sum()  # metres^2
        train_cm = 100 * np.sqrt(sq.item() / (n * n_hand * 30 * 3))
        log = {"train_cm": train_cm, "train_loss": total.item() / -(-n // BATCH)}

        if epoch % TEST_EVERY == 0:
            model.eval()
            with torch.no_grad():
                preds = []
                for k in range(0, len(va_x), 64):
                    inp, _ = make_batch(va_x[k:k + 64], va_o[k:k + 64], va_y[k:k + 64], mean, std, train=False)
                    preds.append(model.predict_action(inp) * std + mean)   # back to metres, (b,30,8,3)
                pred = torch.cat(preds)
                val = ((pred - va_y) ** 2).mean().item()
            if val < best:
                best = val
                save("aina_best.pt")
            log.update({"val_cm": 100 * np.sqrt(val), "best_val_cm": 100 * np.sqrt(best)})
            if epoch % METRICS_EVERY == 0:
                log.update({f"val/{k}": v for k, v in ctx.evaluate(pred.cpu().numpy()).items()})
            print(f"epoch {epoch:4d}  train {train_cm:6.2f} cm  val {100 * np.sqrt(val):6.2f} cm  "
                  f"best {100 * np.sqrt(best):6.2f} cm  ({time.time() - start:.0f} s)")
        wandb.log(log, step=epoch)
        save("aina_last.pt")
        if epoch % SNAPSHOT_EVERY == 0:
            save(f"aina_ep{epoch}.pt")
    wandb.finish()


if __name__ == "__main__":
    main()
