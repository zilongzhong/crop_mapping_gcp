"""Baselines on the region split, scored like every other model.

    majority        predicts the most frequent class in the training regions
    random_forest   pixel classifier on the 21 feature bands, trained on pixels
                    sampled from the training regions only

Writes reports/metrics/{majority,random_forest}.json (+ .confusion.json) and
artifacts/random_forest/pred_<region>.tif class maps for the eval regions.
Usage: python -m models.baselines [--config config/unet.yaml]
"""
import argparse
import time
from pathlib import Path

import numpy as np

import etl  # noqa: F401  (PROJ fix before rasterio)
from etl.config import DEFAULT_CONFIG, load_config, region_path
from etl.raster import clean_labels, nodata_mask, read_region
from evaluation.metrics import confusion_matrix, scores, write_metrics
from evaluation.predict import write_prediction

MAP_DIR = Path("artifacts/random_forest")


def labelled_pixels(cfg, region):
    """(X, y): X (N, C) features and y (N,) labels for the non-ignore pixels of a region."""
    d = cfg["data"]
    x, y_raw = read_region(region_path(d, region), d)
    y = clean_labels(x, y_raw, d)
    keep = y != d["ignore_index"]
    return x[:, keep].T, y[keep]


class MajorityClassifier:
    def fit(self, y, n_classes):
        self.counts_ = np.bincount(y, minlength=n_classes)
        self.class_ = int(self.counts_.argmax())
        return self

    def predict(self, X):
        return np.full(len(X), self.class_, dtype=np.uint8)


def sample_pixels(X, y, n, rng):
    idx = rng.choice(len(y), size=min(n, len(y)), replace=False)
    return X[idx], y[idx]


def predict_chunked(model, X, chunk=200_000):
    return np.concatenate([model.predict(X[i:i + chunk]) for i in range(0, len(X), chunk)])


def evaluate(cfg, predict):
    """Score `predict` on each eval split. Returns (results, confusion matrices)."""
    names = list(cfg["data"]["classes"].values())
    results, cms = {}, {}
    for split in cfg["eval"]["splits"]:
        cm = np.zeros((len(names), len(names)), np.int64)
        for region in cfg["split"][split]:
            X, y = labelled_pixels(cfg, region)
            cm += confusion_matrix(y, predict(X), len(names), cfg["data"]["ignore_index"])
        results[split] = {**scores(cm, names), "regions": list(cfg["split"][split])}
        cms[split] = cm
    return results, cms


def write_maps(cfg, predict, out_dir=MAP_DIR):
    """Class map for every non-no-data pixel of each eval region (255 = no data)."""
    d = cfg["data"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in cfg["eval"]["splits"]:
        for region in cfg["split"][split]:
            path = region_path(d, region)
            x, _ = read_region(path, d)
            valid = ~nodata_mask(x)
            pred = np.full(valid.shape, d["ignore_index"], np.uint8)
            pred[valid] = predict(x[:, valid].T)
            write_prediction(out_dir / f"pred_{region}.tif", pred, path)


def main():
    from sklearn.ensemble import RandomForestClassifier

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    cfg = load_config(ap.parse_args().config)
    rf_cfg = dict(cfg["baselines"]["random_forest"])
    n_classes = len(cfg["data"]["classes"])
    names = list(cfg["data"]["classes"].values())
    out = cfg["eval"]["metrics_dir"]
    rng = np.random.default_rng(rf_cfg["seed"])

    # Training regions only: all labelled pixels for the majority count, a sample for the RF.
    y_all, Xs, ys = [], [], []
    for region in cfg["split"]["train"]:
        X, y = labelled_pixels(cfg, region)
        y_all.append(y)
        sx, sy = sample_pixels(X, y, rf_cfg["samples_per_region"], rng)
        Xs.append(sx)
        ys.append(sy)
        print(f"[train] {region}: {len(y)} labelled pixels, sampled {len(sy)}")

    maj = MajorityClassifier().fit(np.concatenate(y_all), n_classes)
    print(f"majority class: {names[maj.class_]}")
    res, cms = evaluate(cfg, maj.predict)
    res["train_info"] = {"majority_class": names[maj.class_]}
    write_metrics(f"{out}/majority.json", "majority", res, cms)

    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=rf_cfg["n_estimators"], max_depth=rf_cfg["max_depth"],
        min_samples_leaf=rf_cfg["min_samples_leaf"], max_features=rf_cfg["max_features"],
        n_jobs=rf_cfg["n_jobs"], random_state=rf_cfg["seed"],
    ).fit(np.concatenate(Xs), np.concatenate(ys))
    print(f"random forest trained on {sum(map(len, ys))} pixels in {time.time() - t0:.0f}s")
    res_rf, cms_rf = evaluate(cfg, lambda X: predict_chunked(rf, X))
    res_rf["train_info"] = {"n_train_pixels": int(sum(map(len, ys)))}
    write_metrics(f"{out}/random_forest.json", "random_forest", res_rf, cms_rf)
    write_maps(cfg, lambda X: predict_chunked(rf, X))

    for model, r in [("majority", res), ("random_forest", res_rf)]:
        for split in cfg["eval"]["splits"]:
            s = r[split]
            per = "  ".join(f"{n}: F1 {s['per_class'][n]['f1']:.3f} IoU {s['per_class'][n]['iou']:.3f}" for n in names)
            print(f"{model:>14} {split:>4}  OA {s['overall_accuracy']:.4f}  "
                  f"mF1 {s['macro_f1']:.4f}  mIoU {s['mean_iou']:.4f}  | {per}")


if __name__ == "__main__":
    main()
