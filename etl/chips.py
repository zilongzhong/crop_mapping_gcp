"""Cut region rasters into overlapping chips and load region-based splits.

Output in chips.out_dir:
    <split>/x.npy     int16 (N, size, size, C)   feature bands, channels-last (Keras default)
    <split>/y.npy     uint8 (N, size, size)      labels, ignore_index = ignore
    <split>/meta.csv  region,row,col,ignore_frac (chip top-left pixel offsets)
    stats.json        per-band mean/std from train regions only (non-ignore pixels)
    summary.json      chip counts and class fractions per split and region

Usage: python -m etl.chips [--config config/unet.yaml]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .config import DEFAULT_CONFIG, feature_names, load_config, region_path
from .raster import clean_labels, read_region


def grid_starts(length, size, stride):
    """Chip start offsets along one axis. The last chip snaps to the far edge."""
    if length < size:
        return []
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def chip_region(x, y, size, stride, max_ignore_frac, ignore):
    """Yield (row, col, ignore_frac) for chips that keep <= max_ignore_frac ignore pixels."""
    _, h, w = x.shape
    kept, total = [], 0
    for r in grid_starts(h, size, stride):
        for c in grid_starts(w, size, stride):
            total += 1
            frac = float((y[r:r + size, c:c + size] == ignore).mean())
            if frac <= max_ignore_frac:
                kept.append((r, c, frac))
    return kept, total


def class_fracs(y, classes, ignore):
    lab = y[y != ignore]
    counts = np.bincount(lab.ravel(), minlength=max(classes) + 1)
    n = max(int(counts.sum()), 1)
    return {name: round(float(counts[k]) / n, 4) for k, name in classes.items()}


def build(cfg):
    d, ch = cfg["data"], cfg["chips"]
    size, stride, max_ig, ignore = ch["size"], ch["stride"], ch["max_ignore_frac"], d["ignore_index"]
    out_dir = Path(ch["out_dir"])

    summary = {}
    s1 = s2 = None
    n_px = 0
    for split, regions in cfg["split"].items():
        xs, ys, meta, per_region = [], [], [], {}
        for reg in regions:
            x, y_raw = read_region(region_path(d, reg), d)
            y = clean_labels(x, y_raw, d)
            if split == "train":   # normalisation stats: train pixels only, no leakage
                v = x[:, y != ignore].astype(np.float64)
                s1 = v.sum(1) if s1 is None else s1 + v.sum(1)
                s2 = (v ** 2).sum(1) if s2 is None else s2 + (v ** 2).sum(1)
                n_px += v.shape[1]
            kept, total = chip_region(x, y, size, stride, max_ig, ignore)
            xh = np.moveaxis(x, 0, -1)   # (H, W, C) view
            for r, c, frac in kept:
                xs.append(xh[r:r + size, c:c + size])
                ys.append(y[r:r + size, c:c + size])
                meta.append((reg, r, c, round(frac, 4)))
            per_region[reg] = {"kept": len(kept), "dropped": total - len(kept),
                               "class_frac": class_fracs(y, d["classes"], ignore)}
            print(f"[{split}] {reg}: kept {len(kept)}/{total} chips")

        sd = out_dir / split
        sd.mkdir(parents=True, exist_ok=True)
        X = np.stack(xs) if xs else np.zeros((0, size, size, len(feature_names(d))), np.int16)
        Y = np.stack(ys) if ys else np.zeros((0, size, size), np.uint8)
        np.save(sd / "x.npy", X)
        np.save(sd / "y.npy", Y)
        with open(sd / "meta.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["region", "row", "col", "ignore_frac"])
            w.writerows(meta)
        summary[split] = {"n_chips": int(len(X)), "regions": per_region,
                          "class_frac": class_fracs(Y, d["classes"], ignore),
                          "ignore_frac": round(float((Y == ignore).mean()), 4) if len(Y) else None}

    mean = s1 / n_px
    std = np.sqrt(np.maximum(s2 / n_px - mean ** 2, 0))
    stats = {"bands": feature_names(d), "mean": mean.round(4).tolist(), "std": std.round(4).tolist(),
             "n_pixels": int(n_px), "source": "train regions, non-ignore pixels"}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    summary = build(load_config(ap.parse_args().config))
    print(json.dumps({s: {k: v for k, v in s_.items() if k != "regions"} for s, s_ in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
