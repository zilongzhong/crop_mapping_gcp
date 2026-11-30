"""Parity of an Earth Engine prediction map with the local pipeline.

Compares data/ee/unet_ee_<region>_<alias>.tif (exported by ee/predict_on_map.js) with
  - the local prediction map of the same model (artifacts/runs/<run>/unet/pred_<region>.tif):
    per-pixel class agreement on the scored pixels;
  - the labels: the shared metrics, on the same pixels as every other model, compared with
    the offline metrics of that same run (artifacts/runs/<run>/<model>/metrics.json).
Passes if coverage >= 99.9%, agreement >= 99.5% and |mIoU - offline| <= 0.002.
Writes reports/parity/<ee file stem>.json.

Usage: python -m evaluation.parity --ee data/ee/unet_ee_in_lafayette_v0-1-0.tif --run <RUN_ID>
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import etl  # noqa: F401  (PROJ fix before rasterio)
import rasterio
from etl.config import DEFAULT_CONFIG, load_config, region_path
from etl.raster import clean_labels, read_region
from evaluation.metrics import confusion_matrix, scores

THRESHOLDS = {"coverage": 0.999, "agreement": 0.995, "miou_abs_diff": 0.002}


def align(ee_path, ref_path):
    """EE map resampled-free onto the reference grid: same CRS and pixel size, integer
    pixel offset. Returns the EE classes on the reference grid (255 where EE has none)."""
    with rasterio.open(ee_path) as e, rasterio.open(ref_path) as r:
        if e.crs.to_epsg() != r.crs.to_epsg():
            raise SystemExit(f"CRS differs: EE {e.crs} vs reference {r.crs}")
        if not np.allclose(e.res, r.res):
            raise SystemExit(f"pixel size differs: EE {e.res} vs reference {r.res}")
        dc = (e.transform.c - r.transform.c) / r.res[0]
        dr = (r.transform.f - e.transform.f) / r.res[1]
        if not (math.isclose(dc, round(dc), abs_tol=1e-6) and math.isclose(dr, round(dr), abs_tol=1e-6)):
            raise SystemExit(f"grids not aligned: EE origin is ({dc:.3f}, {dr:.3f}) px from the reference")
        dc, dr = int(round(dc)), int(round(dr))
        src = e.read(1)
        out = np.full((r.height, r.width), 255, np.uint8)
        r0, c0 = max(dr, 0), max(dc, 0)
        r1, c1 = min(dr + e.height, r.height), min(dc + e.width, r.width)
        out[r0:r1, c0:c1] = src[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
        return out, {"ee_shape": [e.height, e.width], "ref_shape": [r.height, r.width], "offset_px": [dr, dc]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--ee", required=True)
    ap.add_argument("--run", help="run id whose local map is the reference (default: from cloud/versions.json "
                                  "via the alias in the file name, e.g. ..._v0-1-0.tif)")
    ap.add_argument("--model", default="unet")
    ap.add_argument("--region", help="default: parsed from the file name")
    args = ap.parse_args()

    cfg = load_config(args.config)
    d = cfg["data"]
    names, ignore = list(d["classes"].values()), d["ignore_index"]
    regions = [r for regs in cfg["split"].values() for r in regs]
    region = args.region or next((r for r in regions if r in Path(args.ee).name), None)
    if region is None:
        raise SystemExit(f"cannot tell the region from {args.ee}; pass --region")
    split = next(s for s, regs in cfg["split"].items() if region in regs)
    if not args.run:
        alias = Path(args.ee).stem.split(f"{region}_", 1)[-1]
        versions = json.loads(Path("cloud/versions.json").read_text())
        if alias not in versions:
            raise SystemExit(f"alias {alias!r} not in cloud/versions.json; pass --run")
        args.run = versions[alias]["run"]
        print(f"{alias} = version {versions[alias]['version']}, run {args.run}")

    ref_path = Path("artifacts/runs") / args.run / args.model / f"pred_{region}.tif"
    ee_cls, grid = align(args.ee, ref_path)
    with rasterio.open(ref_path) as r:
        ref_cls = r.read(1)
    x, y_raw = read_region(region_path(d, region), d)
    y = clean_labels(x, y_raw, d)

    scored = y != ignore
    covered = scored & (ee_cls != 255)
    coverage = covered.sum() / scored.sum()
    agreement = float((ee_cls[covered] == ref_cls[covered]).mean())
    ee_scores = scores(confusion_matrix(np.where(covered, y, ignore), np.where(covered, ee_cls, 0),
                                        len(names), ignore), names)
    # Offline metrics of the SAME run that made the reference map (reports/metrics/<model>.json
    # holds whichever version is current, which may be newer than the exported one).
    run_metrics = Path("artifacts/runs") / args.run / args.model / "metrics.json"
    if not run_metrics.exists():
        raise SystemExit(f"{run_metrics} missing; run `make fetch RUN={args.run}`")
    offline = json.loads(run_metrics.read_text())[split]
    diff = ee_scores["mean_iou"] - offline["mean_iou"]
    checks = {"coverage": coverage >= THRESHOLDS["coverage"],
              "agreement": agreement >= THRESHOLDS["agreement"],
              "miou": abs(diff) <= THRESHOLDS["miou_abs_diff"]}

    print(f"grid: EE {grid['ee_shape']} vs local {grid['ref_shape']}, offset {grid['offset_px']} px")
    print(f"coverage of scored pixels: {coverage:.4%}  ({covered.sum():,} of {scored.sum():,})")
    print(f"class agreement with local {args.model} map: {agreement:.4%}")
    print(f"EE map vs labels: OA {ee_scores['overall_accuracy']:.4f}  mF1 {ee_scores['macro_f1']:.4f}  "
          f"mIoU {ee_scores['mean_iou']:.4f}")
    print(f"offline {args.model}:      OA {offline['overall_accuracy']:.4f}  mF1 {offline['macro_f1']:.4f}  "
          f"mIoU {offline['mean_iou']:.4f}   (mIoU diff {diff:+.4f})")
    ok = all(checks.values())
    print("PARITY PASSED" if ok else f"PARITY FAILED: {[k for k, v in checks.items() if not v]}")

    out = Path("reports/parity") / f"{Path(args.ee).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"ee_file": str(args.ee), "region": region, "run": args.run, "model": args.model,
                               "grid": grid, "coverage": round(float(coverage), 6),
                               "agreement": round(agreement, 6), "mean_iou_diff": round(float(diff), 6),
                               "thresholds": THRESHOLDS, "passed": ok,
                               "ee": {k: v for k, v in ee_scores.items()}}, indent=2) + "\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
