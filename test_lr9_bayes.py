import argparse
from pathlib import Path
import glob
import numpy as np
import h5py
import cv2
from tqdm import tqdm

import torch

# ===== matplotlib=====
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ===== 模型 =====
from models_new.unet_lr9_bayes import LR9BayesSR

# ===== 你的原始 ECE / reliability 算法 =====
from src.diagram import reliability_diagram, interval_confidence


# ---------------- metrics ----------------
def psnr(a, b, data_range=1.0, eps=1e-12):
    mse = float(np.mean((a - b) ** 2))
    if mse < eps:
        return 99.0
    return 10.0 * np.log10((data_range ** 2) / mse)


def ssim_gray(img1, img2, data_range=1.0):
    """
    轻量 SSIM（高斯窗口），避免额外依赖
    """
    K1, K2 = 0.01, 0.03
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 * img1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 * img2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu12

    ssim_map = ((2 * mu12 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return float(ssim_map.mean())


def laplace_nll(mu, sigma, gt, eps=1e-4):
    sigma = np.clip(sigma, eps, None)
    return float(np.mean(np.abs(gt - mu) / sigma + np.log(sigma)))


# ---------------- save helpers ----------------
def save_gray_u8(path: Path, img01: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    img01 = np.clip(img01, 0.0, 1.0)
    cv2.imwrite(str(path), (img01 * 255.0 + 0.5).astype(np.uint8))


def _robust_vmax(img: np.ndarray, q=99.0, eps=1e-12):
    vmax = float(np.percentile(img, q))
    if vmax < eps:
        vmax = float(img.max())
    if vmax < eps:
        vmax = 1.0
    return vmax


def save_cmap_with_colorbar(
    path: Path,
    img: np.ndarray,
    cmap: str,
    vmin: float,
    vmax: float,
    label: str = "",
):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=200)
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_axis_off()
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    if label:
        cbar.set_label(label)
    fig.tight_layout(pad=0.0)
    fig.savefig(str(path), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def save_reliability_diagram(bin_conf, bin_acc, out_path: Path, title="Reliability Diagram"):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5), dpi=200)
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Ideal')
    ax.plot(bin_conf, bin_acc, marker='o', label='Model')
    ax.set_xlabel('Average Confidence')
    ax.set_ylabel('Accuracy')
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


# ---------------- inference ----------------
@torch.no_grad()
def infer_one(model, lr9_t, device, bayesian: bool):
    """
    lr9_t: torch (9,h,w) float32 [0,1]

    bayesian=True  -> return pred, sigma
    bayesian=False -> return pred, None
    """
    model.eval()
    out = model(lr9_t.unsqueeze(0).to(device))

    if bayesian:
        pred = out[:, 0:1].clamp(0, 1)
        sigma = out[:, 1:2]
        pred_np = pred[0, 0].detach().cpu().numpy().astype(np.float32)
        sigma_np = sigma[0, 0].detach().cpu().numpy().astype(np.float32)
        return pred_np, sigma_np

    pred = out[:, 0:1].clamp(0, 1)
    pred_np = pred[0, 0].detach().cpu().numpy().astype(np.float32)
    return pred_np, None


def load_model(ckpt_path: str, device, mid_channels=64, scale=1, stem_channels=32, bayesian=True):
    model = LR9BayesSR(
        mid_channels=mid_channels,
        scale=scale,
        stem_channels=stem_channels,
        bayesian=bayesian
    ).to(device)
    sd = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(sd, strict=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", type=str, required=True, help="e.g. dataset_h5/test.h5")
    ap.add_argument("--ckpt", type=str, required=True, help="single checkpoint .pt")
    ap.add_argument("--out_dir", type=str, default="test_outputs")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--mid_channels", type=int, default=64)
    ap.add_argument("--stem_channels", type=int, default=32)
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--loss_type", type=str, default="nll", choices=["nll", "l1"])

    # 原始 ECE / reliability 参数
    ap.add_argument("--ece_epsilon", type=float, default=0.04)
    ap.add_argument("--ece_bins", type=int, default=50)
    ap.add_argument("--ece_threshold", type=float, default=0.05)

    # ensemble for model uncertainty
    ap.add_argument("--ensemble_glob", type=str, default="", help='e.g. "checkpt_lr9_flexible_h5/model_ep*.pt"')
    ap.add_argument("--max_ens", type=int, default=5)

    ap.add_argument("--save_images", action="store_true")
    args = ap.parse_args()

    bayesian = (args.loss_type == "nll")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device if (torch.cuda.is_available() and "cuda" in args.device) else "cpu"
    print("Device:", device)
    print("Loss type:", args.loss_type)
    print("cos lr")

    # ---- prepare models (single or ensemble) ----
    ens_models = []
    if args.ensemble_glob:
        ckpts = sorted(glob.glob(args.ensemble_glob))
        ckpts = ckpts[: max(1, args.max_ens)]
        if len(ckpts) > 0:
            print("Ensemble ckpts:", ckpts)
            for cp in ckpts:
                ens_models.append(
                    load_model(cp, device, args.mid_channels, args.scale, args.stem_channels, bayesian=bayesian)
                )
        else:
            print("[WARN] ensemble_glob matched nothing. Fallback to single ckpt.")

    if not ens_models:
        ens_models = [
            load_model(args.ckpt, device, args.mid_channels, args.scale, args.stem_channels, bayesian=bayesian)
        ]
        print("Using single ckpt:", args.ckpt)

    # ---- open h5 ----
    with h5py.File(args.h5, "r") as f:
        lr_ds = f["lr9"]           # (N,9,h,w) uint8
        hr_ds = f["hr"]            # (N,1,H,W) uint8
        names = f["names"][:] if "names" in f else None
        N = lr_ds.shape[0]
        print("Test samples:", N)

        psnr_list, ssim_list, mae_list, rmse_list = [], [], [], []
        nll_list = []

        # NLL 模式下用于累计 reliability bins
        if bayesian:
            bin_confidences = None
            bin_corrects = None
            bin_totals = None

        for i in tqdm(range(N), desc="Testing"):
            lr9_u8 = lr_ds[i]
            gt_u8 = hr_ds[i, 0]

            lr9 = lr9_u8.astype(np.float32) / 255.0
            gt = gt_u8.astype(np.float32) / 255.0
            lr9_t = torch.from_numpy(lr9).float()

            # ---- ensemble inference ----
            preds = []
            sigmas = []

            for m in ens_models:
                pred, sigma = infer_one(m, lr9_t, device, bayesian=bayesian)
                preds.append(pred)
                if bayesian:
                    sigmas.append(sigma)

            preds = np.stack(preds, axis=0)   # (K,H,W)
            pred_mean = preds.mean(axis=0)

            # model uncertainty: variance of predictions across ensemble
            model_var = preds.var(axis=0)
            model_std = np.sqrt(model_var)

            if bayesian:
                sigmas = np.stack(sigmas, axis=0)      # (K,H,W)
                sigma_mean = sigmas.mean(axis=0)

                # total variance = model_var + data_var
                # Laplace: Var = 2*b^2, b=sigma
                data_var = 2.0 * (sigmas ** 2).mean(axis=0)
                total_std = np.sqrt(model_var + data_var)

                # ---- ECE / reliability  ----
                gt_for_diag = gt[None, None, :, :]
                bin_confidence, bin_correct, bin_total = reliability_diagram(
                    gt_for_diag,
                    preds,
                    sigmas,
                    epsilon=args.ece_epsilon,
                    n_bins=args.ece_bins,
                    threhold=args.ece_threshold
                )

                bin_confidence = np.array(bin_confidence, dtype=np.float64)
                bin_correct = np.array(bin_correct, dtype=np.float64)
                bin_total = np.array(bin_total, dtype=np.float64)

                if bin_confidences is None:
                    bin_confidences = bin_confidence
                    bin_corrects = bin_correct
                    bin_totals = bin_total
                else:
                    bin_confidences += bin_confidence
                    bin_corrects += bin_correct
                    bin_totals += bin_total

                # confidence map 也直接用原始 interval_confidence
                confidence = interval_confidence(
                    preds, sigmas, args.ece_epsilon, num_dropout_ensembles=len(ens_models)
                ).astype(np.float32)
            else:
                sigma_mean = None
                total_std = model_std
                confidence = 1.0 / (total_std + 1e-6)

            # baseline: bicubic from true center view (04_center)
            center_lr = lr9[4]
            H, W = gt.shape
            bic = cv2.resize(center_lr, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)

            # ---- metrics on prediction ----
            psnr_list.append(psnr(pred_mean, gt))
            ssim_list.append(ssim_gray(pred_mean, gt))
            mae_list.append(float(np.mean(np.abs(pred_mean - gt))))
            rmse_list.append(float(np.sqrt(np.mean((pred_mean - gt) ** 2))))

            if bayesian:
                nll_list.append(laplace_nll(pred_mean, np.clip(sigma_mean, 1e-4, None), gt))

            # ---- save images ----
            if args.save_images:
                if names is not None:
                    name = names[i].decode("utf-8") if isinstance(names[i], bytes) else str(names[i])
                else:
                    name = f"sample_{i:05d}"

                sd = out_dir / name
                sd.mkdir(parents=True, exist_ok=True)

                save_gray_u8(sd / "gt.png", gt)
                save_gray_u8(sd / "pred.png", pred_mean)
                save_gray_u8(sd / "bicubic.png", bic)

                abs_err = np.abs(pred_mean - gt)
                vmax_err = _robust_vmax(abs_err, q=99.0)
                save_cmap_with_colorbar(
                    sd / "abs_err_cbar.png",
                    abs_err,
                    cmap="inferno",
                    vmin=0.0,
                    vmax=vmax_err,
                    label="|pred - GT|"
                )

                # model uncertainty std: fixed range 0~0.1
                save_cmap_with_colorbar(
                    sd / "model_uncer_cbar.png",
                    model_std,
                    cmap="magma",
                    vmin=0.0,
                    vmax=0.1,
                    label="model std"
                )

                if bayesian:
                    vmax_sigma = _robust_vmax(sigma_mean, q=99.0)
                    save_cmap_with_colorbar(
                        sd / "sigma_data_cbar.png",
                        sigma_mean,
                        cmap="viridis",
                        vmin=0.0,
                        vmax=vmax_sigma,
                        label="sigma (data)"
                    )

                    vmax_tstd = _robust_vmax(total_std, q=99.0)
                    save_cmap_with_colorbar(
                        sd / "total_uncer_cbar.png",
                        total_std,
                        cmap="plasma",
                        vmin=0.0,
                        vmax=vmax_tstd,
                        label="total std"
                    )

                vmax_conf = _robust_vmax(confidence, q=99.0)
                save_cmap_with_colorbar(
                    sd / "confidence_cbar.png",
                    confidence,
                    cmap="turbo",
                    vmin=0.0,
                    vmax=vmax_conf,
                    label="confidence"
                )

        # ---- summary ----
        def mean_std(x):
            return float(np.mean(x)), float(np.std(x))

        p_m, p_s = mean_std(psnr_list)
        s_m, s_s = mean_std(ssim_list)

        print(f"PSNR  mean={p_m:.4f} std={p_s:.4f}")
        print(f"SSIM  mean={s_m:.4f} std={s_s:.4f}")
        print(f"MAE   mean={np.mean(mae_list):.6f}")
        print(f"RMSE  mean={np.mean(rmse_list):.6f}")

        with open(out_dir / "metrics_summary.txt", "w") as fw:
            fw.write(f"loss_type {args.loss_type}\n")
            fw.write(f"PSNR mean {p_m:.6f} std {p_s:.6f}\n")
            fw.write(f"SSIM mean {s_m:.6f} std {s_s:.6f}\n")
            fw.write(f"MAE  mean {np.mean(mae_list):.6f}\n")
            fw.write(f"RMSE mean {np.mean(rmse_list):.6f}\n")

            if bayesian:
                n_m, n_s = mean_std(nll_list)
                print(f"NLL   mean={n_m:.4f} std={n_s:.4f}")
                fw.write(f"NLL  mean {n_m:.6f} std {n_s:.6f}\n")

                # ----  ECE  ----
                non_zero = np.where(bin_totals > 100)
                if len(non_zero[0]) > 0:
                    bin_conf_plot = bin_confidences[non_zero] / bin_totals[non_zero]
                    bin_acc_plot = bin_corrects[non_zero] / bin_totals[non_zero]
                    bin_ratio = bin_totals[non_zero] / np.sum(bin_totals[non_zero])
                    ece = np.dot(np.abs(bin_conf_plot - bin_acc_plot), bin_ratio)

                    print(f"ECE   = {ece:.6f}")
                    fw.write(f"ECE  {ece:.6f}\n")

                    
                    rel_path = out_dir / "reliability_diagram.png"
                    save_reliability_diagram(
                        bin_conf_plot,
                        bin_acc_plot,
                        rel_path,
                        title="Reliability Diagram"
                    )
                    print("Saved reliability diagram to:", rel_path)
                else:
                    print("[WARN] No valid bins for ECE (bin_totals > 100).")
                    fw.write("ECE  NaN\n")
            else:
                print("L1 mode: skip ECE / reliability diagram.")
                fw.write("ECE  skipped (L1 mode)\n")

        print("Saved outputs to:", out_dir)


if __name__ == "__main__":
    main()