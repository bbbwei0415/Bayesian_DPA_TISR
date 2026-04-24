# -*- coding: utf-8 -*-
import os
from pathlib import Path
import numpy as np
import h5py
import cv2
from tqdm import tqdm


def list_subfolders(folder_path: str):
    root = Path(folder_path)
    subs = [p for p in sorted(root.iterdir()) if p.is_dir()]
    return subs


def read_png_gray_float(path: Path) -> np.ndarray:
    """Read png (uint8/uint16) -> grayscale float32"""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)

    # drop alpha if exists
    if im.ndim == 3 and im.shape[2] == 4:
        im = im[:, :, :3]

    # to gray
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    im = im.astype(np.float32)

    # if integer image, scale to [0,1] roughly
    if im.max() > 1.5:
        if im.max() > 255:
            im = im / 65535.0
        else:
            im = im / 255.0

    return im


def readpng_frames(subfolder: Path, prefix: str, n_frame: int, side: int):
    """
    prefix: "HR_frame_" or "LR_frame_"
    output shape: (n_frame, 1, side, side), float32
    """
    out = np.zeros((n_frame, 1, side, side), dtype=np.float32)
    for k in range(n_frame):
        p = subfolder / f"{prefix}{k}.png"
        im = read_png_gray_float(p)

        if im.shape != (side, side):
            raise ValueError(f"{p} shape {im.shape} != {(side, side)}")

        out[k, 0, :, :] = im
    return out


def normalize_like_yours(lr_in: np.ndarray, hr_in: np.ndarray):
    """
    参考你 MRC 脚本里的归一化方式：
      lr: min-max -> [0,1]
      hr: / max
    """
    lr_min, lr_max = float(lr_in.min()), float(lr_in.max())
    if lr_max > lr_min:
        lr_in = (lr_in - lr_min) / (lr_max - lr_min)
    else:
        lr_in = np.zeros_like(lr_in, dtype=np.float32)

    hr_max = float(hr_in.max())
    if hr_max > 1e-8:
        hr_in = hr_in / hr_max
    else:
        hr_in = np.zeros_like(hr_in, dtype=np.float32)

    return lr_in.astype(np.float32), hr_in.astype(np.float32)


if __name__ == "__main__":
    dataset_root = "./test_project/dataset_tiny"    
    save_path = "./test_project/h5_out"         
    cell_count_valid = 2                       

    n_frame = 7
    lr_side = 512
    hr_side = 1536  # 512*3

    os.makedirs(save_path, exist_ok=True)
    outputfile_train = os.path.join(save_path, "train.h5")
    outputfile_valid = os.path.join(save_path, "valid.h5")

    subfolders = list_subfolders(dataset_root)
    if len(subfolders) == 0:
        raise RuntimeError(f"No subfolders found in {dataset_root}")

    # -------------------
    # TRAIN
    # -------------------
    with h5py.File(outputfile_train, "w") as h5_file:
        lr_group = h5_file.create_group("lr")
        hr_group = h5_file.create_group("hr")

        patch_idx = 0
        for i in tqdm(range(cell_count_valid, len(subfolders)), desc="Packing TRAIN"):
            sd = subfolders[i]

            lr_in = readpng_frames(sd, "LR_frame_", n_frame, lr_side)
            hr_in = readpng_frames(sd, "HR_frame_", n_frame, hr_side)
            lr_in, hr_in = normalize_like_yours(lr_in, hr_in)

            # 写入：每个样本一个dataset（与你的代码一致）
            lr_group.create_dataset(str(patch_idx), data=lr_in, compression="gzip", compression_opts=4)
            hr_group.create_dataset(str(patch_idx), data=hr_in, compression="gzip", compression_opts=4)

            patch_idx += 1

    # -------------------
    # VALID
    # -------------------
    with h5py.File(outputfile_valid, "w") as h5_file:
        lr_group = h5_file.create_group("lr")
        hr_group = h5_file.create_group("hr")

        patch_idx = 0
        for i in tqdm(range(min(cell_count_valid, len(subfolders))), desc="Packing VALID"):
            sd = subfolders[i]

            lr_in = readpng_frames(sd, "LR_frame_", n_frame, lr_side)
            hr_in = readpng_frames(sd, "HR_frame_", n_frame, hr_side)
            lr_in, hr_in = normalize_like_yours(lr_in, hr_in)

            lr_group.create_dataset(str(patch_idx), data=lr_in, compression="gzip", compression_opts=4)
            hr_group.create_dataset(str(patch_idx), data=hr_in, compression="gzip", compression_opts=4)

            patch_idx += 1

    print("Saved:")
    print("  ", outputfile_train)
    print("  ", outputfile_valid)