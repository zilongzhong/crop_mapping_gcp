"""Side-by-side class maps for one region: label vs random forest vs U-Net vs Attention U-Net.

Rows: full region, a zoomed window, and per-model error maps.
Each model's map comes from the run recorded in its reports/metrics/<model>.json.
Usage: python -m evaluation.figures [--region in_lafayette]
Writes reports/figures/<region>_predictions.png
"""
import argparse
import json
from pathlib import Path

import numpy as np

import etl  # noqa: F401
import rasterio
from etl.config import DEFAULT_CONFIG, feature_names, load_config, region_path
from etl.raster import clean_labels, nodata_mask, read_region

# Categorical slots 1-3 of the reference palette (validated all-pairs, light mode),
# assigned in class order; ignore / no-data is a neutral, not a hue.
CLASS_COLORS = ["#257de0", "#f47230", "#00b894"]        # other, corn, soybean
IGNORE_COLOR = "#e6e6e6"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
ERR_OK, ERR_BAD = "#ececec", "#dc3c3d"   # wrong = status "critical" red, always labelled


def read_map(path):
    with rasterio.open(path) as s:
        return s.read(1)


def colorize(labels, ignore):
    rgb = np.empty(labels.shape + (3,), np.float32)
    rgb[:] = _hex(IGNORE_COLOR)
    for k, c in enumerate(CLASS_COLORS):
        rgb[labels == k] = _hex(c)
    rgb[labels == ignore] = _hex(IGNORE_COLOR)
    return rgb


def _hex(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)


def true_color(x, feats, period="p2"):
    rgb = np.stack([x[feats.index(f"{b}_{period}")] for b in ("b4", "b3", "b2")], -1).astype(np.float32)
    valid = rgb.sum(-1) > 0
    lo, hi = np.percentile(rgb[valid], [2, 98], axis=0)
    out = np.clip((rgb - lo) / (hi - lo), 0, 1) ** 0.8
    out[~valid] = 1.0
    return out


def busiest_window(y, size, ignore, n_classes):
    """Window with the most even class mix (entropy), so the zoom is not cherry-picked
    on model disagreement."""
    best, best_rc = -1, (0, 0)
    for r in range(0, y.shape[0] - size + 1, size // 2):
        for c in range(0, y.shape[1] - size + 1, size // 2):
            w = y[r:r + size, c:c + size]
            lab = w[w != ignore]
            if lab.size < 0.8 * w.size:
                continue
            p = np.bincount(lab, minlength=n_classes) / lab.size
            h = -(p[p > 0] * np.log(p[p > 0])).sum()
            if h > best:
                best, best_rc = h, (r, c)
    return best_rc


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--run-id", help="unused; kept for compatibility (runs come from the metrics files)")
    ap.add_argument("--region", default="in_lafayette")
    ap.add_argument("--zoom", type=int, default=256)
    args = ap.parse_args()

    cfg = load_config(args.config)
    d = cfg["data"]
    ignore, names = d["ignore_index"], list(d["classes"].values())
    path = region_path(d, args.region)
    x, y_raw = read_region(path, d)
    y = clean_labels(x, y_raw, d)
    split = next(s for s, regs in cfg["split"].items() if args.region in regs)

    def current(key):
        """(display title, folder with pred_<region>.tif) of the model in reports/metrics/<key>.json."""
        info = json.loads((Path(cfg["eval"]["metrics_dir"]) / f"{key}.json").read_text())["train_info"]
        return Path("artifacts/runs") / info["run_id"] / key, info.get("version")

    models = [("Random forest", "random_forest", Path("artifacts/random_forest"))]
    for title, key in (("U-Net", "unet"), ("Attention U-Net", "attention_unet"), ("Ensemble", "ensemble")):
        folder, version = current(key)
        models.append((f"{title} {version}" if version else title, key, folder))
    preds, subtitles = {}, {}
    for title, key, folder in models:
        preds[key] = read_map(folder / f"pred_{args.region}.tif")
        s = json.loads((Path(cfg["eval"]["metrics_dir"]) / f"{key}.json").read_text())[split]
        subtitles[key] = f"OA {s['overall_accuracy']:.3f} · mIoU {s['mean_iou']:.3f}"

    r0, c0 = busiest_window(y, args.zoom, ignore, len(names))
    zs = (slice(r0, r0 + args.zoom), slice(c0, c0 + args.zoom))
    scored = y != ignore

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 20, "text.color": INK,
                         "axes.titlecolor": INK, "axes.edgecolor": GRID})
    ncol = 2 + len(models)
    fig, axes = plt.subplots(3, ncol, figsize=(4.4 * ncol, 15), dpi=110, facecolor="white")
    panels = [("Sentinel-2", true_color(x, feature_names(d)), "true colour, period 2"),
              ("Label (CDL)", colorize(y, ignore), f"{int(scored.sum()):,} scored pixels")]
    panels += [(t, colorize(np.where(scored | (preds[k] == ignore), preds[k], preds[k]), ignore), subtitles[k])
               for t, k, _ in models]

    for col, (title, img, sub) in enumerate(panels):
        for row, view in ((0, (slice(None), slice(None))), (1, zs)):
            ax = axes[row, col]
            ax.imshow(img[view], interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=26, fontweight="bold", loc="left", pad=34)
                ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=21, color=MUTED, va="bottom")
                for ec, lw in (("white", 3.0), (INK, 1.2)):      # haloed so it shows on dark imagery
                    ax.add_patch(Rectangle((c0, r0), args.zoom, args.zoom, fill=False, ec=ec, lw=lw))
            else:
                ax.set_title(f"zoom {args.zoom * 10 / 1000:.2f} km", fontsize=21, color=MUTED, loc="left")

    axes[2, 0].axis("off")
    axes[2, 1].axis("off")
    for col, (title, key, _) in enumerate(models, start=2):
        ax = axes[2, col]
        err = np.full(y.shape + (3,), _hex("#ffffff"), np.float32)
        err[scored] = _hex(ERR_OK)
        wrong = scored & (preds[key] != y)
        err[wrong] = _hex(ERR_BAD)
        ax.imshow(err, interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title("errors", fontsize=22, loc="left")
        ax.text(0, -0.03, f"{wrong.sum() / scored.sum():.2%} wrong", transform=ax.transAxes,
                fontsize=22, color=MUTED, va="top")

    handles = [Patch(fc=c, ec="none", label=n) for c, n in zip(CLASS_COLORS, names)]
    handles += [Patch(fc=IGNORE_COLOR, ec="none", label="not scored")]
    axes[2, 0].legend(handles=handles, loc="upper left", frameon=False, fontsize=23, title="Classes",
                      title_fontproperties={"weight": "bold", "size": 24}, alignment="left")
    err_handles = [Patch(fc=ERR_OK, ec="none", label="correct"), Patch(fc=ERR_BAD, ec="none", label="wrong")]
    axes[2, 1].legend(handles=err_handles, loc="upper left", frameon=False, fontsize=23, title="Error maps",
                      title_fontproperties={"weight": "bold", "size": 24}, alignment="left")
    fig.suptitle(f"Lafayette, Indiana: test region, never seen in training" if args.region == "in_lafayette"
                 else f"{args.region} ({split} region)", x=0.01, ha="left", fontsize=30, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = Path("reports/figures") / f"{args.region}_predictions.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
