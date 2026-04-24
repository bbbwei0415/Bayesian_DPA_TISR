import os
import argparse
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from models_new.unet_lr9_bayes import LR9BayesSR


class H5LR9HRDataset(Dataset):
    def __init__(self, h5_path: str, patch_size=128, train=True):
        self.h5_path = h5_path
        self.patch = patch_size
        self.train = bool(train)

        self._h5 = None
        self._lr = None
        self._hr = None
        self._N = None

        with h5py.File(self.h5_path, "r") as f:
            self._N = f["lr9"].shape[0]
            self.lr_shape = f["lr9"].shape[2:]
            self.hr_shape = f["hr"].shape[2:]

        if tuple(self.lr_shape) != tuple(self.hr_shape):
            raise ValueError(
                f"LR and HR must have the same size, but got "
                f"LR={self.lr_shape}, HR={self.hr_shape} in {self.h5_path}"
            )

    def __len__(self):
        return self._N

    def _lazy_open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
            self._lr = self._h5["lr9"]
            self._hr = self._h5["hr"]

    def __getitem__(self, idx):
        self._lazy_open()

        lr9 = self._lr[idx]
        hr = self._hr[idx, 0]

        lr9 = lr9.astype(np.float32) / 255.0
        hr = hr.astype(np.float32) / 255.0

        h, w = lr9.shape[1:]
        H, W = hr.shape

        if (h, w) != (H, W):
            raise ValueError(f"LR/HR size mismatch at idx={idx}: lr={(h, w)}, hr={(H, W)}")

        if self.train and self.patch is not None:
            ps = self.patch
            if ps > h or ps > w:
                raise ValueError(f"patch_size={ps} is larger than image size {(h, w)}")

            y = np.random.randint(0, h - ps + 1)
            x = np.random.randint(0, w - ps + 1)

            lr9 = lr9[:, y:y+ps, x:x+ps]
            hr = hr[y:y+ps, x:x+ps]

        lr9_t = torch.from_numpy(lr9).float()
        hr_t = torch.from_numpy(hr).float().unsqueeze(0)
        return lr9_t, hr_t


def laplace_nll(mu, sigma, gt, eps=1e-4):
    sigma = torch.clamp(sigma, min=eps)
    return (torch.abs(gt - mu) / sigma + torch.log(sigma)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5_dir", type=str, default="dataset_h5")
    ap.add_argument("--loss_type", type=str, default="nll", choices=["nll", "l1"])
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--patch_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=4)

    # epochs 由输入值决定
    ap.add_argument("--epochs", type=int, required=True,
                    help="total number of training epochs")

    # 初始 lr 和最小 lr
    ap.add_argument("--lr", type=float, default=2e-4,
                    help="initial learning rate")
    ap.add_argument("--lr_min", type=float, default=5e-5,
                    help="minimum learning rate for cosine annealing; will be clamped to >= 5e-5")

    ap.add_argument("--lambda_l1", type=float, default=0.05,
                    help="only used when loss_type=nll")
    ap.add_argument("--mid_channels", type=int, default=64)
    ap.add_argument("--stem_channels", type=int, default=32)
    ap.add_argument("--save_dir", type=str, default="checkpt_lr9_bayes_h5_nll")
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    bayesian = (args.loss_type == "nll")

    if args.epochs <= 0:
        raise ValueError(f"epochs must be positive, but got {args.epochs}")

    # 最小 lr 为 5e-5
    if args.lr_min < 5e-5:
        print(f"[WARN] lr_min={args.lr_min} is lower than 5e-5, clamped to 5e-5.")
        args.lr_min = 5e-5

    # 最小lr自动修正
    if args.lr < args.lr_min:
        print(f"[WARN] initial lr={args.lr} is smaller than lr_min={args.lr_min}, reset lr to lr_min.")
        args.lr = args.lr_min

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.save_dir, exist_ok=True)

    train_set = H5LR9HRDataset(
        str(Path(args.h5_dir) / "train.h5"),
        patch_size=args.patch_size,
        train=True
    )
    valid_set = H5LR9HRDataset(
        str(Path(args.h5_dir) / "valid.h5"),
        patch_size=None,
        train=False
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    valid_loader = DataLoader(
        valid_set,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    model = LR9BayesSR(
        mid_channels=args.mid_channels,
        scale=args.scale,
        stem_channels=args.stem_channels,
        bayesian=bayesian
    ).to(device)

    # optimizer
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))

    # scheduler: 从 args.lr 平滑衰减到 args.lr_min
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=args.epochs,
        eta_min=args.lr_min
    )

    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    print("Device:", device)
    print("Loss type:", args.loss_type)
    print("Train samples:", len(train_set), " Valid samples:", len(valid_set))
    print(f"Epochs: {args.epochs}")
    print(f"Initial lr: {args.lr}")
    print(f"Minimum lr: {args.lr_min}")

    lr9, hr = next(iter(train_loader))
    with torch.no_grad():
        out = model(lr9.to(device))
    print("lr9:", lr9.shape, "hr:", hr.shape, "out:", out.shape)

    if out.shape[-2:] != hr.shape[-2:]:
        raise RuntimeError(
            f"Model output size {tuple(out.shape[-2:])} does not match "
            f"HR size {tuple(hr.shape[-2:])}."
        )

    if bayesian and out.shape[1] != 2:
        raise RuntimeError(f"NLL mode expects 2 output channels, but got {out.shape[1]}.")
    if (not bayesian) and out.shape[1] != 1:
        raise RuntimeError(f"L1 mode expects 1 output channel, but got {out.shape[1]}.")

    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        # 当前 epoch 实际使用的 lr
        cur_lr = opt.param_groups[0]["lr"]

        for lr9, hr in train_loader:
            lr9 = lr9.to(device, non_blocking=True)
            hr = hr.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=args.amp):
                out = model(lr9)

                if bayesian:
                    mu = out[:, 0:1]
                    sigma = out[:, 1:2]
                    nll = laplace_nll(mu, sigma, hr)
                    l1 = F.l1_loss(mu, hr)
                    loss = nll + args.lambda_l1 * l1
                else:
                    pred = out
                    loss = F.l1_loss(pred, hr)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            total_loss += float(loss.item())

        avg_train = total_loss / len(train_loader)

        model.eval()
        with torch.no_grad():
            vloss = 0.0
            for lr9, hr in valid_loader:
                lr9 = lr9.to(device, non_blocking=True)
                hr = hr.to(device, non_blocking=True)

                out = model(lr9)

                if bayesian:
                    mu = out[:, 0:1]
                    sigma = out[:, 1:2]
                    nll = laplace_nll(mu, sigma, hr)
                    l1 = F.l1_loss(mu, hr)
                    vloss += float((nll + args.lambda_l1 * l1).item())
                else:
                    pred = out
                    vloss += float(F.l1_loss(pred, hr).item())

            avg_valid = vloss / len(valid_loader)

        if ep % 10 == 0:
            print(
                f"Epoch {ep:04d} | lr={cur_lr:.6e} | train={avg_train:.6f} | valid={avg_valid:.6f}",
                flush=True
            )

        if ep % 20 == 0:
            torch.save(model.state_dict(), Path(args.save_dir) / f"model_ep{ep:04d}.pt")

        # 每个 epoch 结束后更新 lr
        scheduler.step()

    torch.save(model.state_dict(), Path(args.save_dir) / "model_final.pt")
    print("Done. Saved to", args.save_dir)


if __name__ == "__main__":
    main()