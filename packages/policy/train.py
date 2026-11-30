import time
from pathlib import Path

import numpy as np
import torch
import wandb

from dataset import load_aligned, make_samples
from model import Policy


OUT = Path(__file__).parent / "policies"          # packages/policy/policies

VAL = {25, 26}         # episodes held out for validation
OVERFIT = False        # True: train on episode 8 only, no augmentation (sanity check)
EPOCHS = 2000          
STATS = OUT / "stats.pt"   # mean/std saved here, evaluate.py needs them too

BATCH = 32             # we can optimize it
LR = 1e-4              # learning rate also we can optimize it
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")   # TF32: faster matmuls, nearly the same accuracy
LAST = OUT / "last.pt"   # full checkpoint (model + optimizer + epoch) for resuming
RESUME = False           # True: continue from last.pt


def to_torch(*arrays):
    """NumPy arrays -> float tensors on the GPU (or CPU)."""
    return [torch.from_numpy(a).float().to(device) for a in arrays]

def compute_stats(tips, obj):
    """Mean and std of every hand and object point in the TRAINING samples.
    Returns two arrays of shape (3,): one value per axis x, y, z."""
    tips = tips.reshape(-1,3)
    obj = obj.reshape(-1,3)
    points = np.concatenate([tips, obj])
    mean = np.mean(points, axis=0)
    std = np.std(points, axis=0)
    return mean, std

def norm(x, mean, std):
    x = (x - mean) / std     
    return x

def unnorm(x, mean, std):
    x = x *std + mean
    return x

def augment(tips, obj, target):
    """AINA's augmentation (from their released code).
    tips (B,10,8,3), obj (B,10,500,3), target (B,30,8,3)."""
    B, T = tips.shape[0], tips.shape[1]           # batch size, 10 past steps

    
    hand_noise = torch.randn(B, T, 1, 3, device=device) * 0.015    # Gaussian, std 1.5 cm
    tips = tips + hand_noise

    # big 10 cm jumps, but only on about 5% of the numbers (rare tracking glitches).
    obj_noise = torch.randn(B, T, 1, 3, device=device) * 0.10      # std 10 cm
    keep = torch.rand_like(obj) < 0.05            # same shape as obj, True ~5% of the time
    obj = obj + obj_noise * keep                  # True counts as 1, False as 0

    # centre to rotate around - all points (500 object + 8 hand) at the first input frame, averaged -> (B,3)
    first = torch.cat([obj[:, 0], tips[:, 0]], dim=1)   # (B,508,3)
    c = first.mean(dim=1)[:, None, None, :]             # (B,1,1,3)

    # random yaw (turn around the vertical axis), +-30 degrees 
    th = (torch.rand(B, device=device) * 2 - 1) * np.radians(30)
    R = torch.zeros(B, 3, 3, device=device)
    R[:, 0, 0], R[:, 0, 1] = torch.cos(th), -torch.sin(th)
    R[:, 1, 0], R[:, 1, 1] = torch.sin(th), torch.cos(th)
    R[:, 2, 2] = 1

    # random shift: x, y up to +-30 cm, z only +-5 cm ---
    shift = (torch.rand(B, 1, 1, 3, device=device) * 2 - 1) * 0.30
    shift[..., 2] = shift[..., 2].clamp(-0.05, 0.05)    # "..." = all the axes before the last

    # apply the same rotation + shift to everything ---
    def tf(x):                                     # (B,T,P,3) -> same shape
        return (x - c) @ R.transpose(1, 2)[:, None] + c + shift

    return tf(tips), tf(obj), tf(target)           # target got no noise, only the movement

def main():
    tips, obj, target, ep = make_samples(load_aligned())
    if OVERFIT:
        tr = va = ep == 8
    else:
        va = np.isin(ep, list(VAL))
        tr = ~va & (ep >= 2)
    tr_x, tr_o, tr_y = to_torch(tips[tr], obj[tr], target[tr])
    va_x, va_o, va_y = to_torch(tips[va], obj[va], target[va])
    n = len(tr_x)
    print(f"device {device}, train {n}, val {len(va_x)}")

    mean, std = to_torch(*compute_stats(tips[tr], obj[tr]))   # (3,) each, from training data only
    torch.save({"mean": mean.cpu(), "std": std.cpu()}, STATS)
    print(f"mean {mean.tolist()}  std {std.tolist()}")

    model = Policy().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    best, start = float("inf"), time.time()

    first = 0
    if RESUME and LAST.exists():
        ck = torch.load(LAST, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        first, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed at epoch {first}, best val {100 * np.sqrt(best):.2f} cm")

    wandb.init(project="imitate-aria",
               config={"epochs": EPOCHS, "batch": BATCH, "lr": LR,
                       "val": sorted(VAL), "overfit": OVERFIT,
                       "train_samples": n, "val_samples": len(va_x),
                       "normalize": True, "augment": "aina_code"})
    wandb.watch(model, log="gradients", log_freq=1700)   
    
    for epoch in range(first,EPOCHS):
        model.train()                                    # training mode (dropout on)
        order = torch.randperm(n, device=device)         # shuffle every epoch
        total = torch.zeros((), device=device)
        for k in range(0, n, BATCH):
            idx = order[k:k + BATCH]
            x, o, y = tr_x[idx], tr_o[idx], tr_y[idx]
            if not OVERFIT:
                x, o, y = augment(x, o, y)
            pred = model(norm(x, mean, std), norm(o, mean, std))      # model sees normalized points
            loss = ((pred - norm(y, mean, std)) ** 2).mean()          # MSE in normalized units
            opt.zero_grad()
            loss.backward()
            opt.step()
            err = ((unnorm(pred.detach(), mean, std) - y) ** 2).mean()  # same error in metres, for cm logs
            total += err * len(idx)
        total = total.item()                             # one GPU wait per epoch

        model.eval()                                     # evaluation mode (dropout off)
        with torch.no_grad():                            # no corrections needed here
            pred = model(norm(va_x, mean, std), norm(va_o, mean, std))
            val = ((unnorm(pred, mean, std) - va_y) ** 2).mean().item()   # metres, comparable to old runs
        if val < best:
            best = val
            torch.save(model.state_dict(), OUT / "policy_best.pt")

        train_cm = 100 * np.sqrt(total / n)
        val_cm = 100 * np.sqrt(val)
        wandb.log({"train_cm": train_cm, "val_cm": val_cm,
                   "best_val_cm": 100 * np.sqrt(best)}, step=epoch)

        if epoch % 20 == 0:
            # sqrt(MSE) in cm: roughly "how far off is a fingertip, on average"
            print(f"epoch {epoch:4d}  train {train_cm:6.2f} cm  "
                  f"val {val_cm:6.2f} cm  ({time.time()-start:.0f} s)")
        if epoch % 50 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "epoch": epoch, "best": best}, LAST)
    wandb.finish()


if __name__ == "__main__":
    main()