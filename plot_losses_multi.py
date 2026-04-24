import re
import argparse
from pathlib import Path
import matplotlib.pyplot as plt

def split_runs(log_path: str):
    pat = re.compile(r"Epoch\s+(\d+).*train=([0-9.eE+-]+).*valid=([0-9.eE+-]+)")
    runs = []
    cur = {"epochs": [], "train": [], "valid": []}
    last_ep = None

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            ep = int(m.group(1))
            tr = float(m.group(2))
            va = float(m.group(3))

            # epoch 回到更小 -> 新 run
            if last_ep is not None and ep <= last_ep and len(cur["epochs"]) > 0:
                runs.append(cur)
                cur = {"epochs": [], "train": [], "valid": []}

            cur["epochs"].append(ep)
            cur["train"].append(tr)
            cur["valid"].append(va)
            last_ep = ep

    if len(cur["epochs"]) > 0:
        runs.append(cur)
    return runs

def save_one_run(r, out_path: Path, title: str):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(r["epochs"], r["train"], label="Train loss")
    plt.plot(r["epochs"], r["valid"], label="Valid loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--runs", required=True, help="e.g. 0,2 (0-based)")
    ap.add_argument("--out_dir", default="plots", help="folder to save images")
    ap.add_argument("--prefix", default="loss_run", help="output filename prefix")
    args = ap.parse_args()

    runs = split_runs(args.log)
    if not runs:
        raise RuntimeError("No epoch lines found in log.")

    idxs = [int(x.strip()) for x in args.runs.split(",") if x.strip() != ""]
    for i in idxs:
        if i < 0 or i >= len(runs):
            raise ValueError(f"run index {i} out of range. total runs={len(runs)}")

    out_dir = Path(args.out_dir)
    for i in idxs:
        out_path = out_dir / f"{args.prefix}_{i}.png"
        save_one_run(runs[i], out_path, title=f"Train/Valid Loss (Run {i})")
        print("Saved:", out_path)

    print(f"Found {len(runs)} runs in total.")

if __name__ == "__main__":
    main()