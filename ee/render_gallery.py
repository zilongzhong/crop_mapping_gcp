"""Gallery of the Earth Engine demo layers for every region, rendered by Earth Engine itself
from the same assets the app uses (static mode): Sentinel-2 true colour, U-Net prediction,
CDL-derived label and wrong pixels.

Usage: python ee/render_gallery.py [--alias v0-2-0] [--out reports/figures/ee_static_demo_v0-2-0.png]
"""
import argparse
import io
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import ee
import google.auth
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SCOPES = ["https://www.googleapis.com/auth/cloud-platform", "https://www.googleapis.com/auth/earthengine"]
REGIONS = {"ia_ames": "Ames, IA (train)", "il_champaign": "Champaign, IL (train)",
           "mn_mankato": "Mankato, MN (train)", "ne_mead": "Mead, NE (validation)",
           "in_lafayette": "Lafayette, IN (test)"}
CLASSES = ["other", "corn", "soybean"]
PALETTE = ["257de0", "f47230", "00b894"]      # same class colours as the app and reports/figures
WRONG, IGNORE, INK, MUTED = "dc3c3d", "e6e6e6", "#1f1f1f", "#6b6b6b"


def thumb(image, region, size, tries=5):
    """PNG thumbnail from Earth Engine; retries transient 5xx responses."""
    for attempt in range(tries):
        try:
            url = image.getThumbURL({"region": region, "dimensions": size, "crs": "EPSG:5070", "format": "png"})
            with urllib.request.urlopen(url, timeout=120) as r:
                return plt.imread(io.BytesIO(r.read()), format="png")
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="v0-2-0")
    ap.add_argument("--size", type=int, default=420)
    ap.add_argument("--out")
    args = ap.parse_args()
    out = Path(args.out or f"reports/figures/ee_static_demo_{args.alias}.png")

    project = subprocess.run(["gcloud", "config", "get-value", "project"], capture_output=True, text=True).stdout.strip()
    creds, _ = google.auth.default(scopes=SCOPES)
    ee.Initialize(creds, project=project)
    root = f"projects/{project}/assets/cropmap"
    white = ee.Image.constant([255, 255, 255]).visualize(min=0, max=255)
    blank = ee.Image.constant(0).visualize(palette=[IGNORE])

    cols = ["Sentinel-2 true colour (p2)", f"U-Net {args.alias} (app layer)", "Label (CDL-derived)", "Wrong vs label"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
    fig, axes = plt.subplots(len(REGIONS), 4, figsize=(13, 3.3 * len(REGIONS)), dpi=130, facecolor="white")
    for row, (region, title) in enumerate(REGIONS.items()):
        src = ee.Image(f"{root}/cornbelt_{region}_2024")
        pred = ee.Image(f"{root}/pred_unet_{args.alias}_{region}").select("class")
        has = src.select(["b2_p1", "b2_p2", "b2_p3", "b8_p2"]).reduce(ee.Reducer.anyNonZero())
        label = src.select("label").updateMask(src.select("label").neq(255)).updateMask(has)  # no-data corners
        geom = src.geometry()
        layers = [
            white.blend(src.select(["b4_p2", "b3_p2", "b2_p2"]).updateMask(has).visualize(min=0, max=2500)),
            blank.blend(pred.visualize(min=0, max=2, palette=PALETTE)),
            blank.blend(label.visualize(min=0, max=2, palette=PALETTE)),
            ee.Image.constant(0).visualize(palette=["f2f2f2"]).blend(
                pred.neq(label).selfMask().visualize(palette=[WRONG])),
        ]
        wrong_rate = pred.neq(label).reduceRegion(ee.Reducer.mean(), geom, crs=src.projection(),
                                                  maxPixels=1e8).values().get(0).getInfo()
        for col, img in enumerate(layers):
            ax = axes[row, col]
            ax.imshow(thumb(img.clip(geom), geom, args.size), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#d9d9d9")
            if row == 0:
                ax.set_title(cols[col], fontsize=11, fontweight="bold", loc="left")
        axes[row, 0].set_ylabel(title, fontsize=11, color=INK)
        axes[row, 3].text(0, -0.04, f"{wrong_rate:.2%} of scored pixels wrong", transform=axes[row, 3].transAxes,
                          fontsize=9, color=MUTED, va="top")
    handles = [Patch(fc="#" + c, label=n) for c, n in zip(PALETTE, CLASSES)]
    handles += [Patch(fc="#" + IGNORE, label="no data / ignore"), Patch(fc="#" + WRONG, label="wrong vs label")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Earth Engine demo layers (static mode), rendered by Earth Engine from the app's assets",
                 x=0.01, y=1.012, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
