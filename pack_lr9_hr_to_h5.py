# pack_lr9_hr_to_h5.py
import argparse
from pathlib import Path
import cv2
import numpy as np
import h5py
from tqdm import tqdm

NAMES_9 = [
    "00_y_minus_x_minus_third.png",
    "01_y_minus_x_zero.png",
    "02_y_minus_x_plus_third.png",
    "03_y_zero_x_minus_third.png",
    "04_center.png",
    "05_y_zero_x_plus_third.png",
    "06_y_plus_x_minus_third.png",
    "07_y_plus_x_zero.png",
    "08_y_plus_x_plus_third.png",
]


def imread_gray_u8(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"Cannot read image: {path}")

    if im.ndim == 3 and im.shape[2] == 4:
        im = im[:, :, :3]

    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    # 统一为 uint8，训练时再 /255.0
    if im.dtype == np.uint16:
        im = (im / 257.0).astype(np.uint8)
    elif im.dtype != np.uint8:
        im = np.clip(im, 0, 255).astype(np.uint8)

    return im  # (H, W), uint8


def hr_path_from_lr_stem(hr_root: Path, lr_stem: str) -> Path:
    # LR_00257 -> HR_00257.png
    if lr_stem.startswith("LR_"):
        num = lr_stem.split("_", 1)[-1]
        return hr_root / f"HR_{num}.png"
    # fallback
    return hr_root / f"{lr_stem}.png"


def pack_split(dataset_root: Path, split: str, out_h5: Path):
    lr_root = dataset_root / "LR_multi" / split
    hr_root = dataset_root / "HR" / split

    if not lr_root.exists():
        raise RuntimeError(f"LR folder not found: {lr_root}")
    if not hr_root.exists():
        raise RuntimeError(f"HR folder not found: {hr_root}")

    samples = sorted([p for p in lr_root.iterdir() if p.is_dir()])
    if not samples:
        raise RuntimeError(f"No samples found in: {lr_root}")

    # 用第一条样本确定 LR 和 HR 尺寸
    first = samples[0]
    first_lr = first / NAMES_9[0]
    if not first_lr.exists():
        raise FileNotFoundError(f"Missing first LR frame: {first_lr}")

    lr0 = imread_gray_u8(first_lr)
    h, w = lr0.shape

    first_hr_path = hr_path_from_lr_stem(hr_root, first.name)
    if not first_hr_path.exists():
        raise FileNotFoundError(f"First HR not found: {first_hr_path}")

    hr0 = imread_gray_u8(first_hr_path)
    H, W = hr0.shape

    out_h5.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(out_h5, "w") as f:
        N = len(samples)

        # lr9: (N, 9, h, w)
        d_lr = f.create_dataset(
            "lr9",
            shape=(N, 9, h, w),
            dtype=np.uint8,
            chunks=(1, 9, h, w),
            compression="lzf"
        )

        # hr: (N, 1, H, W)
        d_hr = f.create_dataset(
            "hr",
            shape=(N, 1, H, W),
            dtype=np.uint8,
            chunks=(1, 1, H, W),
            compression="lzf"
        )

        dt = h5py.string_dtype(encoding="utf-8")
        d_names = f.create_dataset("names", shape=(N,), dtype=dt)

        for i, sd in enumerate(tqdm(samples, desc=f"Packing {split}")):
            stem = sd.name
            d_names[i] = stem

            # 读取 LR9
            lr_list = []
            for fn in NAMES_9:
                p = sd / fn
                if not p.exists():
                    raise FileNotFoundError(f"Missing LR frame: {p}")
                im = imread_gray_u8(p)
                if im.shape != (h, w):
                    raise ValueError(
                        f"Inconsistent LR shape in {p}: got {im.shape}, expected {(h, w)}"
                    )
                lr_list.append(im)

            lr9 = np.stack(lr_list, axis=0)  # (9, h, w)
            d_lr[i] = lr9

            # 读取 HR
            hp = hr_path_from_lr_stem(hr_root, stem)
            if not hp.exists():
                raise FileNotFoundError(f"HR not found for {stem}: {hp}")

            hr = imread_gray_u8(hp)
            if hr.shape != (H, W):
                raise ValueError(
                    f"Inconsistent HR shape in {hp}: got {hr.shape}, expected {(H, W)}"
                )

            d_hr[i, 0] = hr

    print(f"[OK] wrote: {out_h5} (N={len(samples)}, lr={h}x{w}, hr={H}x{W})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", type=str, default="dataset_multi")
    ap.add_argument("--out_dir", type=str, default="dataset_h5")
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)

    for split in ["train", "valid", "test"]:
        pack_split(dataset_root, split, out_dir / f"{split}.h5")


if __name__ == "__main__":
    main()