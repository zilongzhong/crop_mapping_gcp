"""Train U-Net / Attention U-Net on the chips, keep the epoch with the best val
(Nebraska) mean IoU, then score the full val/test rasters with the shared metrics,
on the same pixels as the baselines.

Runs locally or on Vertex AI. Inputs are read as files (on Vertex via the
/gcs/<bucket> mount); --out-dir may be a local path or a gs:// URI.

    python -m models.train --models unet attention_unet \
        --chips-dir data/chips --raw-dir data/raw --out-dir artifacts/run-local
"""
import argparse
import csv
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np

import etl  # noqa: F401  (PROJ fix before rasterio)
from etl.config import DEFAULT_CONFIG, load_config, region_path
from etl.raster import clean_labels, nodata_mask, read_region
from evaluation.metrics import confusion_matrix, scores, write_metrics
from evaluation.predict import predict_raster, write_prediction

MODELS = ("unet", "attention_unet")


def class_weights(y, n_classes, ignore, mode):
    """Per-class loss weights. "none": all 1. "balanced": inverse frequency over the
    labelled training pixels, scaled so the mean weight per labelled pixel is 1."""
    if mode in (None, "none"):
        return np.ones(n_classes, np.float32)
    if mode != "balanced":
        raise ValueError(f"class_weight must be none or balanced, got {mode!r}")
    y = np.asarray(y)
    counts = np.bincount(y[y != ignore].ravel(), minlength=n_classes)[:n_classes]
    if (counts == 0).any():
        raise ValueError(f"class absent from training labels: counts {counts.tolist()}")
    return (counts.sum() / (n_classes * counts.astype(np.float64))).astype(np.float32)


def make_dataset(x, y, batch, ignore, training, augment, seed, class_w=None):
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)

    cw = None if class_w is None else tf.constant(class_w, tf.float32)

    def prep(xi, yi):
        valid = tf.not_equal(yi, ignore)
        yi = tf.cast(tf.where(valid, yi, tf.zeros_like(yi)), tf.int32)
        w = tf.cast(valid, tf.float32)                               # ignore pixels: zero loss weight
        if cw is not None:
            w = w * tf.gather(cw, yi)                                # optional class weighting
        return tf.cast(xi, tf.float32), yi, w

    def aug(xi, yi, w):                                              # the 8 dihedral transforms
        c = xi.shape[-1]
        s = tf.concat([xi, tf.cast(yi, tf.float32)[..., None], w[..., None]], axis=-1)
        s = tf.image.rot90(s, tf.random.uniform([], 0, 4, dtype=tf.int32))
        s = tf.cond(tf.random.uniform([]) < 0.5, lambda: tf.image.flip_left_right(s), lambda: s)
        return s[..., :c], tf.cast(s[..., c], tf.int32), s[..., c + 1]

    ds = ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE)
    if training and augment:
        ds = ds.map(aug, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def upload_dir(local, dest):
    """Copy a local directory tree to a local path or gs:// URI."""
    import tensorflow as tf

    for root, _, files in os.walk(local):
        rel = os.path.relpath(root, local)
        target = dest if rel == "." else f"{dest}/{rel}"
        tf.io.gfile.makedirs(target)
        for f in files:
            tf.io.gfile.copy(os.path.join(root, f), f"{target}/{f}", overwrite=True)


def best_so_far(history_csv):
    """Best val_miou in an existing history (after a Spot preemption + resume)."""
    import tensorflow as tf

    if not tf.io.gfile.exists(history_csv):
        return None
    with tf.io.gfile.GFile(history_csv) as f:
        vals = [float(r["val_miou"]) for r in csv.DictReader(f) if r.get("val_miou")]
    return max(vals) if vals else None


def train_one(name, cfg, args, data, stats):
    import tensorflow as tf

    from models.unet import build_unet

    d, m, t, p = cfg["data"], cfg["model"], cfg["train"], cfg["predict"]
    n_classes, ignore = len(d["classes"]), d["ignore_index"]
    names = list(d["classes"].values())
    dest = f"{args.out_dir.rstrip('/')}/{name}"
    work = Path(tempfile.mkdtemp(prefix=f"{name}-"))
    tf.io.gfile.makedirs(dest)
    tf.keras.utils.set_random_seed(t["seed"])

    model = build_unet(n_bands=data["x_train"].shape[-1], n_classes=n_classes,
                       mean=stats["mean"], variance=np.square(stats["std"]).tolist(),
                       base_filters=m["base_filters"], depth=m["depth"], dropout=m["dropout"],
                       attention=name == "attention_unet", name=name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(t["learning_rate"]),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        weighted_metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc"),
                          tf.keras.metrics.MeanIoU(num_classes=n_classes, sparse_y_true=True,
                                                   sparse_y_pred=False, name="miou")],
    )
    cw = class_weights(data["y_train"], n_classes, ignore, t.get("class_weight", "none"))
    print(f"[{name}] class weights ({t.get('class_weight', 'none')}): {dict(zip(names, cw.round(3).tolist()))}")
    train_ds = make_dataset(data["x_train"], data["y_train"], t["batch_size"], ignore, True, t["augment"], t["seed"],
                            class_w=cw)
    val_ds = make_dataset(data["x_val"], data["y_val"], t["batch_size"], ignore, False, False, t["seed"])

    history_csv = f"{dest}/history.csv"
    ckpt = str(work / "best.keras")
    callbacks = [
        tf.keras.callbacks.BackupAndRestore(f"{dest}/backup"),       # resume after Spot preemption
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_miou", mode="max", save_best_only=True,
                                           initial_value_threshold=best_so_far(history_csv)),
        tf.keras.callbacks.EarlyStopping(monitor="val_miou", mode="max", patience=t["early_stopping_patience"]),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_miou", mode="max", factor=0.5,
                                             patience=t["reduce_lr_patience"], min_lr=1e-5),
        tf.keras.callbacks.CSVLogger(str(work / "history.csv")),
    ]
    t0 = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs or t["epochs"],
                     steps_per_epoch=args.max_steps, validation_steps=args.max_steps,
                     callbacks=callbacks, verbose=2)
    train_s = time.time() - t0
    vm = hist.history["val_miou"]
    print(f"[{name}] trained {len(vm)} epochs in {train_s:.0f}s, best val mIoU {max(vm):.4f}")

    best = tf.keras.models.load_model(ckpt, compile=False) if os.path.exists(ckpt) else model
    best.export(str(work / "saved_model"))                          # inference SavedModel for serving

    # Score whole rasters: same pixels as the baselines (every non-ignore pixel once).
    results, cms = {}, {}
    for split in cfg["eval"]["splits"]:
        cm = np.zeros((n_classes, n_classes), np.int64)
        for region in cfg["split"][split]:
            path = region_path(d, region)
            x, y_raw = read_region(path, d)
            y = clean_labels(x, y_raw, d)
            prob = predict_raster(lambda b: best(b, training=False), x, n_classes,
                                  p["tile"], p["stride"], p["batch_size"])
            pred = prob.argmax(-1).astype(np.uint8)
            cm += confusion_matrix(y, pred, n_classes, ignore)
            pred[nodata_mask(x)] = ignore
            write_prediction(work / f"pred_{region}.tif", pred, path)
        results[split] = {**scores(cm, names), "regions": list(cfg["split"][split])}
        cms[split] = cm
        s = results[split]
        print(f"[{name}] {split}: OA {s['overall_accuracy']:.4f} mF1 {s['macro_f1']:.4f} mIoU {s['mean_iou']:.4f}")
    results["train_info"] = {
        "run_id": args.run_id, "epochs_run": len(vm), "best_epoch": int(np.argmax(vm)) + 1,
        "best_val_chip_miou": round(float(max(vm)), 6), "train_seconds": round(train_s, 1),
        "params": int(best.count_params()),
        "version": cfg.get("version"), "class_weight": t.get("class_weight", "none"),
        "class_weights": [round(float(v), 4) for v in cw],
    }
    write_metrics(work / "metrics.json", name, results, cms)

    # Append this session's history to any pre-preemption history, then upload everything.
    if tf.io.gfile.exists(history_csv):
        with tf.io.gfile.GFile(history_csv) as f:
            old = f.read()
        new = (work / "history.csv").read_text().split("\n", 1)[1]
        (work / "history.csv").write_text(old.rstrip("\n") + "\n" + new)
    upload_dir(str(work), dest)
    print(f"[{name}] outputs -> {dest}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--chips-dir", help="override chips.out_dir (e.g. /gcs/<bucket>/datasets/chips/<md5>)")
    ap.add_argument("--raw-dir", help="override data.raw_dir")
    ap.add_argument("--out-dir", required=True, help="local path or gs:// URI")
    ap.add_argument("--run-id", default="local")
    ap.add_argument("--epochs", type=int, help="override train.epochs (smoke tests)")
    ap.add_argument("--max-steps", type=int, help="steps per epoch cap (smoke tests)")
    args = ap.parse_args()

    import tensorflow as tf

    cfg = load_config(args.config)
    if args.raw_dir:
        cfg["data"]["raw_dir"] = args.raw_dir
    chips = Path(args.chips_dir or cfg["chips"]["out_dir"])
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TF {tf.__version__}, Python {platform.python_version()}, GPUs: {[g.name for g in gpus] or 'none'}")

    data = {f"{k}_{s}": np.load(chips / s / f"{k}.npy") for s in ("train", "val") for k in ("x", "y")}
    stats = json.loads((chips / "stats.json").read_text())
    print({k: v.shape for k, v in data.items()})

    tf.io.gfile.makedirs(args.out_dir)
    with tf.io.gfile.GFile(f"{args.out_dir.rstrip('/')}/run_info.json", "w") as f:
        json.dump({"run_id": args.run_id, "args": vars(args), "config": cfg, "tf": tf.__version__,
                   "gpus": [g.name for g in gpus], "image": os.environ.get("IMAGE_URI")},
                  f, indent=2, default=str)
    for name in args.models:
        train_one(name, cfg, args, data, stats)


if __name__ == "__main__":
    main()
