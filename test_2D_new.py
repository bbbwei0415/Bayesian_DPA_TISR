# By Buwei Dong, 2026 
import argparse
import yaml
import math
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from skimage.metrics import structural_similarity as ssim
from scipy.optimize import leastsq

from src.Testdataset_2D import TestDataset
from model_2D.models.backbones.sr_backbones import DPATISR
from src.diagram import reliability_diagram, interval_confidence
from src.loss import lossfun


# -------------------- helpers --------------------
def enable_dropout(model):
    """Enable dropout layers during test-time (MC Dropout)."""
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()


def linear_error(p, gt, pre):
    return p[0] * pre + p[1] - gt


def linear_trans(gt, pre):
    p0 = [1, 0]
    result = leastsq(linear_error, p0, args=(gt.ravel(), pre.ravel()))
    a, b = result[0]
    return a * pre + b


def calc_psnr(sr, hr):
    # Note: this is "fit-aligned" PSNR (non-standard but you already use it)
    sr = linear_trans(hr, sr)
    diff = (sr - hr)
    mse = np.mean((diff) ** 2)
    return -10 * math.log10(mse + 1e-12)


def calc_ssim(sr, hr):
    sr = linear_trans(hr, sr)
    hr = hr.astype(np.float32)
    sr = sr.astype(np.float32)
    data_range = float(hr.max() - hr.min())
    if data_range == 0:
        return 1.0
    return ssim(sr, hr, data_range=data_range)


def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def robust_minmax(x, p=(1, 99)):
    x = np.asarray(x, dtype=np.float32)
    vmin = float(np.percentile(x, p[0]))
    vmax = float(np.percentile(x, p[1]))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    return vmin, vmax


def save_cmap_png(arr2d, out_path, cmap="viridis", p=(1, 99), vmin=None, vmax=None):
    """Save a 2D array as a colored PNG using a colormap."""
    mkdir(os.path.dirname(out_path))
    if vmin is None or vmax is None:
        vmin, vmax = robust_minmax(arr2d, p=p)
    plt.imsave(out_path, arr2d, cmap=cmap, vmin=vmin, vmax=vmax)


# -------------------- main --------------------
parser = argparse.ArgumentParser(description='Input a config file.')
parser.add_argument('--config', help='Config file path')
args = parser.parse_args()

with open(args.config) as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

# output folders
mkdir(config['save_path'])
mkdir(os.path.join(config['save_path'], 'Confidence'))
mkdir(os.path.join(config['save_path'], 'Data'))
mkdir(os.path.join(config['save_path'], 'Model'))
mkdir(os.path.join(config['save_path'], 'SR'))

# visualization folders (new)
VIS_ROOT = os.path.join(config['save_path'], 'Vis')
mkdir(VIS_ROOT)
mkdir(os.path.join(VIS_ROOT, 'SR'))
mkdir(os.path.join(VIS_ROOT, 'Data'))
mkdir(os.path.join(VIS_ROOT, 'Model'))
mkdir(os.path.join(VIS_ROOT, 'Confidence'))
mkdir(os.path.join(VIS_ROOT, 'GT'))
mkdir(os.path.join(VIS_ROOT, 'ERR'))
mkdir(os.path.join(VIS_ROOT, 'PLOTS'))

# colormaps (you can change here)
CMAP_SR = "gray"
CMAP_DATA = "magma"
CMAP_MODEL = "plasma"
CMAP_CONF = "viridis"
CMAP_ERR = "inferno"

epsilon = 0.04

model = torch.nn.DataParallel(
    DPATISR(mid_channels=config['mid_channels'],
            extraction_nblocks=config['extraction_nblocks'],
            propagation_nblocks=config['propagation_nblocks'],
            reconstruction_nblocks=config['reconstruction_nblocks'],
            factor=config['factor'],
            bayesian=config['bayesian'])
).cuda()

num_dropout_ensembles = 6 if config['bayesian'] else 1

checkpt = torch.load(config['inference_checkpt'])
model.module.load_state_dict(checkpt)

loss_fn = lossfun()

# IMPORTANT: if you want consistency, usually use scale=config['factor']
# (your original code hard-coded scale=2)
test_dataset = TestDataset(config['test_dataset_path'], scale=config.get('factor', 2))
dataloader = DataLoader(dataset=test_dataset,
                        batch_size=1,
                        shuffle=False,
                        num_workers=config['num_workers'],
                        pin_memory=True)

count = 0
patch_size = 512
factor = config['factor']

# histogram settings (assume normalized to [0,1])
HIST_BINS = 256
HIST_RANGE = (0.0, 1.0)
ERR_BINS = 256
ERR_RANGE = (-0.5, 0.5)

gt_hist = np.zeros(HIST_BINS, dtype=np.float64)
sr_hist = np.zeros(HIST_BINS, dtype=np.float64)
err_hist = np.zeros(ERR_BINS, dtype=np.float64)

with torch.no_grad():
    model.eval()
    if config['bayesian']:
        enable_dropout(model)

    psnr_list = []
    ssim_list = []

    with tqdm(dataloader, desc="Testing") as tepoch:
        for inp, gt in tepoch:
            # pre-allocate (your original style)
            mean = np.ndarray((num_dropout_ensembles, factor * patch_size, factor * patch_size), dtype=np.float32)
            data_uncertainty = np.ndarray((num_dropout_ensembles, factor * patch_size, factor * patch_size),
                                          dtype=np.float32)

            count += 1
            inp = inp.float().cuda(non_blocking=True)
            gt = gt.float().cuda(non_blocking=True)

            # only center frame (t=3)
            gt = gt[:, 3, :, :, :]

            for i in range(num_dropout_ensembles):
                oup = model(inp)
                oup = oup[:, 3, :, :, :]  # center frame output

                SR_y = oup[0, 0:1, :, :].permute(1, 2, 0).cpu().numpy().astype(np.float32).squeeze(2)
                mean[i, :, :] = SR_y

                if config['bayesian']:
                    std_y = oup[0, 1:2, :, :].permute(1, 2, 0).cpu().numpy().astype(np.float32).squeeze(2)
                    data_uncertainty[i, :, :] = std_y

            # reliability accumulation (unchanged)
            if config['bayesian']:
                bin_confidence, bin_correct, bin_total = reliability_diagram(
                    gt.data.cpu().numpy(), mean, data_uncertainty, epsilon
                )
                bin_correct = np.array(bin_correct)
                bin_confidence = np.array(bin_confidence)
                bin_total = np.array(bin_total)

                if count == 1:
                    bin_confidences = bin_confidence
                    bin_corrects = bin_correct
                    bin_totals = bin_total
                else:
                    bin_confidences += bin_confidence
                    bin_corrects += bin_correct
                    bin_totals += bin_total

            SR_result = np.mean(mean, axis=0)

            if config['bayesian']:
                data_uncertainty_result = np.mean(data_uncertainty, axis=0)
                model_uncertainty_result = np.std(mean, axis=0)
                confidence = interval_confidence(mean, data_uncertainty, config['epsilon'], num_dropout_ensembles)

            # GT -> numpy 2D
            gt_np = gt.squeeze(0).squeeze(0).cpu().numpy()

            # metrics
            psnr_val = calc_psnr(SR_result, gt_np)
            ssim_val = calc_ssim(SR_result, gt_np)
            psnr_list.append(psnr_val)
            ssim_list.append(ssim_val)

            # histograms (overall)
            gt_counts, _ = np.histogram(gt_np.ravel(), bins=HIST_BINS, range=HIST_RANGE)
            sr_counts, _ = np.histogram(SR_result.ravel(), bins=HIST_BINS, range=HIST_RANGE)
            err = (SR_result - gt_np)
            err_counts, _ = np.histogram(err.ravel(), bins=ERR_BINS, range=ERR_RANGE)
            gt_hist += gt_counts
            sr_hist += sr_counts
            err_hist += err_counts

            # save raw tif (unchanged behavior, but enforce float32)
            Image.fromarray(SR_result.astype(np.float32)).save(
                os.path.join(config['save_path'], 'SR', f'super_res{count}.tif')
            )

            if config['bayesian']:
                Image.fromarray(data_uncertainty_result.astype(np.float32)).save(
                    os.path.join(config['save_path'], 'Data', f'datauncer{count}.tif')
                )
                Image.fromarray(model_uncertainty_result.astype(np.float32)).save(
                    os.path.join(config['save_path'], 'Model', f'modeluncer{count}.tif')
                )
                Image.fromarray(confidence.astype(np.float32)).save(
                    os.path.join(config['save_path'], 'Confidence', f'confidence{count}.tif')
                )

            # -------------------- NEW: colormap visualizations --------------------
            # Use the same vmin/vmax for GT and SR for fair visual comparison
            vmin, vmax = robust_minmax(gt_np, p=(1, 99))

            save_cmap_png(gt_np,
                          os.path.join(VIS_ROOT, 'GT', f'gt{count}_{CMAP_SR}.png'),
                          cmap=CMAP_SR, vmin=vmin, vmax=vmax)

            save_cmap_png(SR_result,
                          os.path.join(VIS_ROOT, 'SR', f'sr{count}_{CMAP_SR}.png'),
                          cmap=CMAP_SR, vmin=vmin, vmax=vmax)

            # abs error heatmap
            abs_err = np.abs(err)
            save_cmap_png(abs_err,
                          os.path.join(VIS_ROOT, 'ERR', f'abs_err{count}_{CMAP_ERR}.png'),
                          cmap=CMAP_ERR, p=(1, 99))

            if config['bayesian']:
                save_cmap_png(data_uncertainty_result,
                              os.path.join(VIS_ROOT, 'Data', f'datauncer{count}_{CMAP_DATA}.png'),
                              cmap=CMAP_DATA, p=(1, 99))

                save_cmap_png(model_uncertainty_result,
                              os.path.join(VIS_ROOT, 'Model', f'modeluncer{count}_{CMAP_MODEL}.png'),
                              cmap=CMAP_MODEL, p=(1, 99))

                save_cmap_png(confidence,
                              os.path.join(VIS_ROOT, 'Confidence', f'confidence{count}_{CMAP_CONF}.png'),
                              cmap=CMAP_CONF, p=(1, 99))

    # ECE (unchanged)
    if config['bayesian']:
        non_zero = np.where(bin_totals > 100)
        bin_confidences = bin_confidences[non_zero] / bin_totals[non_zero]
        bin_corrects = bin_corrects[non_zero] / bin_totals[non_zero]
        bin_ratio = bin_totals[non_zero] / np.sum(bin_totals[non_zero])
        ECE = np.dot(np.abs(bin_confidences - bin_corrects), bin_ratio)
        print("ECE:", ECE)

    print("Mean PSNR:", float(np.mean(psnr_list)))
    print("Mean SSIM:", float(np.mean(ssim_list)))

# -------------------- NEW: plots (boxplot + histograms) --------------------
# 2) Boxplots for PSNR and SSIM
plt.figure()
plt.boxplot(psnr_list, vert=True)
plt.ylabel("PSNR")
plt.title("PSNR Boxplot")
plt.savefig(os.path.join(VIS_ROOT, 'PLOTS', 'psnr_boxplot.png'), dpi=200, bbox_inches='tight')
plt.close()

plt.figure()
plt.boxplot(ssim_list, vert=True)
plt.ylabel("SSIM")
plt.title("SSIM Boxplot")
plt.savefig(os.path.join(VIS_ROOT, 'PLOTS', 'ssim_boxplot.png'), dpi=200, bbox_inches='tight')
plt.close()

# 3) GT vs SR histogram + error distribution
# normalize hist to probability
gt_hist_norm = gt_hist / (gt_hist.sum() + 1e-12)
sr_hist_norm = sr_hist / (sr_hist.sum() + 1e-12)
err_hist_norm = err_hist / (err_hist.sum() + 1e-12)

bin_edges = np.linspace(HIST_RANGE[0], HIST_RANGE[1], HIST_BINS + 1)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

plt.figure()
plt.plot(bin_centers, gt_hist_norm, label="GT")
plt.plot(bin_centers, sr_hist_norm, label="SR")
plt.xlabel("Pixel value")
plt.ylabel("Probability")
plt.title("Histogram: GT vs SR")
plt.legend()
plt.savefig(os.path.join(VIS_ROOT, 'PLOTS', 'hist_gt_vs_sr.png'), dpi=200, bbox_inches='tight')
plt.close()

err_edges = np.linspace(ERR_RANGE[0], ERR_RANGE[1], ERR_BINS + 1)
err_centers = (err_edges[:-1] + err_edges[1:]) / 2

plt.figure()
plt.plot(err_centers, err_hist_norm)
plt.xlabel("SR - GT")
plt.ylabel("Probability")
plt.title("Error distribution (SR - GT)")
plt.savefig(os.path.join(VIS_ROOT, 'PLOTS', 'error_distribution.png'), dpi=200, bbox_inches='tight')
plt.close()

# reliability diagram save order (save then show)
if config['bayesian']:
    mkdir('result')
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], linestyle='--', label='Ideal')
    ax.plot(bin_confidences, bin_corrects, marker='o', label='Model')
    ax.set_xlabel('Average Confidence')
    ax.set_ylabel('Accuracy')
    ax.set_title('Reliability Diagram')
    ax.legend()
    plt.savefig('result/Reliable-diagram.png', dpi=200, bbox_inches='tight')
    plt.show()