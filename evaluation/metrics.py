"""Pixel metrics shared by every model (baselines, U-Net, Attention U-Net).

Ignore pixels (label == ignore_index) are excluded from all scores.
"""
import json
from pathlib import Path

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes, ignore_index=255):
    """(K, K) counts, rows = truth, cols = prediction, ignore pixels dropped."""
    t = np.asarray(y_true).ravel()
    p = np.asarray(y_pred).ravel()
    keep = t != ignore_index
    t, p = t[keep].astype(np.int64), p[keep].astype(np.int64)
    if t.size and (p.min() < 0 or p.max() >= n_classes):
        raise ValueError(f"predictions outside [0, {n_classes})")
    return np.bincount(t * n_classes + p, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def _ratio(num, den):
    return float(num) / float(den) if den else float("nan")


def scores(cm, class_names):
    """Overall accuracy, per-class precision/recall/F1/IoU, macro F1 and mean IoU.

    A class with no truth and no prediction pixels gets NaN and is left out of
    the macro averages. A class that is present but never predicted scores 0.
    """
    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    per_class = {}
    for k, name in enumerate(class_names):
        per_class[name] = {
            "precision": _ratio(tp[k], tp[k] + fp[k]) if tp[k] + fp[k] else 0.0 if fn[k] else float("nan"),
            "recall": _ratio(tp[k], tp[k] + fn[k]),
            "f1": _ratio(2 * tp[k], 2 * tp[k] + fp[k] + fn[k]),
            "iou": _ratio(tp[k], tp[k] + fp[k] + fn[k]),
            "support": int(cm[k].sum()),
        }
    f1 = np.array([v["f1"] for v in per_class.values()])
    iou = np.array([v["iou"] for v in per_class.values()])
    return {
        "overall_accuracy": _ratio(tp.sum(), cm.sum()),
        "macro_f1": float(np.nanmean(f1)) if np.isfinite(f1).any() else float("nan"),
        "mean_iou": float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan"),
        "n_pixels": int(cm.sum()),
        "per_class": per_class,
    }


def write_metrics(path, model, results, confusion=None):
    """results: {split: scores(...) + {"regions": [...]}}. Confusion matrices go to a sidecar file
    so `dvc metrics show` stays readable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rounded = json.loads(json.dumps(results), parse_float=lambda s: round(float(s), 6))
    path.write_text(json.dumps({"model": model, **rounded}, indent=2) + "\n")
    if confusion is not None:
        side = path.with_name(f"{path.stem}.confusion.json")
        side.write_text(json.dumps({s: np.asarray(cm).tolist() for s, cm in confusion.items()}) + "\n")
