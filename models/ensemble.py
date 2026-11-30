"""Soft-voting ensemble of U-Net and Attention U-Net: a weighted mean of the members'
softmax probabilities (config `ensemble`), then argmax. Scored on the same pixels as
every other model.

Runs in the training image; CPU is fine for inference:
    python -m models.ensemble --models-dir artifacts/runs/<RUN_ID> --raw-dir data/raw --run-id <RUN_ID>
Reads <models-dir>/<member>/best.keras and writes <models-dir>/ensemble/
{metrics.json, metrics.confusion.json, pred_<region>.tif}. Each member is re-scored too,
as a check against the metrics its training run reported.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import etl  # noqa: F401  (PROJ fix before rasterio)
from etl.config import DEFAULT_CONFIG, load_config, region_path
from etl.raster import clean_labels, nodata_mask, read_region
from evaluation.metrics import confusion_matrix, scores, write_metrics
from evaluation.predict import predict_raster, write_prediction


def combine(probs, weights):
    """Weighted mean of per-member probability maps (each (..., K)); weights are normalised."""
    w = np.asarray(weights, dtype=np.float64)
    if len(probs) != len(w) or len(w) == 0 or (w < 0).any() or w.sum() == 0:
        raise ValueError("need one non-negative weight per member, not all zero")
    if len({p.shape for p in probs}) != 1:
        raise ValueError("member probability maps differ in shape")
    w = w / w.sum()
    return sum(wi * p for wi, p in zip(w, probs)).astype(np.float32)


def main():
    import tensorflow as tf

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--models-dir", required=True, help="run folder holding <member>/best.keras")
    ap.add_argument("--raw-dir", help="override data.raw_dir")
    ap.add_argument("--run-id", default="local")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.raw_dir:
        cfg["data"]["raw_dir"] = args.raw_dir
    d, p, ens = cfg["data"], cfg["predict"], cfg["ensemble"]
    names, ignore = list(d["classes"].values()), d["ignore_index"]
    k = len(names)
    root = Path(args.models_dir)
    members = ens["members"]
    nets = {m: tf.keras.models.load_model(root / m / "best.keras", compile=False) for m in members}
    out = root / "ensemble"
    out.mkdir(parents=True, exist_ok=True)

    results, cms = {}, {}
    member_cms = {m: {} for m in members}
    for split in cfg["eval"]["splits"]:
        cm = np.zeros((k, k), np.int64)
        mcm = {m: np.zeros((k, k), np.int64) for m in members}
        for region in cfg["split"][split]:
            path = region_path(d, region)
            x, y_raw = read_region(path, d)
            y = clean_labels(x, y_raw, d)
            probs = []
            for m in members:
                pm = predict_raster(lambda b, net=nets[m]: net(b, training=False), x, k,
                                    p["tile"], p["stride"], p["batch_size"])
                mcm[m] += confusion_matrix(y, pm.argmax(-1), k, ignore)
                probs.append(pm)
            pred = combine(probs, ens["weights"]).argmax(-1).astype(np.uint8)
            cm += confusion_matrix(y, pred, k, ignore)
            pred[nodata_mask(x)] = ignore
            write_prediction(out / f"pred_{region}.tif", pred, path)
        results[split] = {**scores(cm, names), "regions": list(cfg["split"][split])}
        cms[split] = cm
        for m in members:
            member_cms[m][split] = mcm[m]

    results["train_info"] = {"run_id": args.run_id, "members": members,
                             "weights": [float(w) for w in ens["weights"]],
                             "method": "weighted mean of softmax probabilities, argmax"}
    write_metrics(out / "metrics.json", "ensemble", results, cms)

    print(f"{'model':>15} {'split':>5}  {'OA':>7} {'mF1':>7} {'mIoU':>7}   (training-run value)")
    for m in members:
        ref_path = root / m / "metrics.json"
        ref = json.loads(ref_path.read_text()) if ref_path.exists() else {}
        for split, c in member_cms[m].items():
            s = scores(c, names)
            r = ref.get(split, {})
            print(f"{m:>15} {split:>5}  {s['overall_accuracy']:.5f} {s['macro_f1']:.5f} {s['mean_iou']:.5f}"
                  f"   ({r.get('overall_accuracy', float('nan')):.5f} {r.get('macro_f1', float('nan')):.5f}"
                  f" {r.get('mean_iou', float('nan')):.5f})")
    for split in cfg["eval"]["splits"]:
        s = results[split]
        print(f"{'ensemble':>15} {split:>5}  {s['overall_accuracy']:.5f} {s['macro_f1']:.5f} {s['mean_iou']:.5f}")


if __name__ == "__main__":
    main()
