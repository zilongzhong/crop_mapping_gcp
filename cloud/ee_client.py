"""Send tiles to a served model the way Earth Engine does (SERIALIZED_TF_TENSORS) and check
the answers. Works against local TF Serving or a Vertex AI endpoint.

  check   a few real tiles (EE-sized and odd-sized): served output vs the trained Keras
          model run directly -> max |prob diff|, class agreement, payload size, latency
  score   EE-style tiling over a whole region (tile + overlap on each side, centre kept),
          requests packed under EE's 1.5 MB maxPayloadBytes default -> the shared metrics,
          on the same pixels as every other model

Runs in the training image (needs TF to serialize tensors):
  python -m cloud.ee_client check --url http://localhost:8501/v1/models/unet:predict \
      --keras artifacts/runs/<RUN>/unet/best.keras
For Vertex endpoints pass --url https://...:predict and set ACCESS_TOKEN.
"""
import argparse
import base64
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

import etl  # noqa: F401  (PROJ fix before rasterio)
from etl.config import DEFAULT_CONFIG, feature_names, load_config, region_path
from etl.raster import clean_labels, read_region
from evaluation.metrics import confusion_matrix, scores
from evaluation.predict import ee_windows

EE_MAX_PAYLOAD = 1_500_000      # ee.Model.fromVertexAi maxPayloadBytes default


def encode_instance(tile_hwc, bands):
    import tensorflow as tf
    return {b: base64.urlsafe_b64encode(tf.io.serialize_tensor(tf.constant(tile_hwc[..., i], tf.float32)).numpy())
            .decode() for i, b in enumerate(bands)}


def decode_prediction(s):
    import tensorflow as tf
    raw = base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
    return tf.io.parse_tensor(raw, tf.float32).numpy()


def post(url, instances, token=None):
    body = json.dumps({"instances": instances}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    return [decode_prediction(p) for p in out["predictions"]], len(body), time.time() - t0


def direct_predict(net, tile_hwc, multiple):
    """Trained model run directly, with the same pad-and-crop as the export wrapper."""
    import tensorflow as tf
    x = tf.constant(tile_hwc[None], tf.float32)
    h, w = tile_hwc.shape[:2]
    xp = tf.pad(x, [[0, 0], [0, (-h) % multiple], [0, (-w) % multiple], [0, 0]], mode="SYMMETRIC")
    return net(xp, training=False).numpy()[0, :h, :w]


def cmd_check(args, cfg, token):
    import tensorflow as tf
    d = cfg["data"]
    bands = feature_names(d)
    multiple = 2 ** cfg["model"]["depth"]
    x, _ = read_region(region_path(d, args.region), d)
    xh = np.moveaxis(x, 0, -1).astype(np.float32)
    net = tf.keras.models.load_model(args.keras, compile=False)
    ee = args.tile + 2 * args.overlap
    cases = [(300, 300, ee, ee), (500, 620, ee, ee), (700, 200, ee, ee), (400, 400, 100, 84)]
    ok = True
    for r, c, h, w in cases:
        tile = xh[r:r + h, c:c + w]
        (served,), nbytes, dt = post(args.url, [encode_instance(tile, bands)], token)
        ref = direct_predict(net, tile, multiple)
        diff = float(np.abs(served - ref).max())
        agree = float((served.argmax(-1) == ref.argmax(-1)).mean())
        good = served.shape == ref.shape and diff < 1e-3 and agree > 0.999
        ok &= good
        print(f"tile {h}x{w} @({r},{c}): shape {served.shape}, max|diff| {diff:.2e}, "
              f"class agreement {agree:.4%}, payload {nbytes / 1e6:.2f} MB, {dt * 1000:.0f} ms "
              f"{'OK' if good else 'MISMATCH'}")
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return 0 if ok else 1


def cmd_score(args, cfg, token):
    d = cfg["data"]
    bands, ignore = feature_names(d), d["ignore_index"]
    names = list(d["classes"].values())
    x, y_raw = read_region(region_path(d, args.region), d)
    y = clean_labels(x, y_raw, d)
    xh = np.moveaxis(x, 0, -1).astype(np.float32)
    h, w, _ = xh.shape
    t, o = args.tile, args.overlap
    padded = np.zeros((h + 2 * o + t, w + 2 * o + t, xh.shape[-1]), np.float32)   # outside image = 0 (masked)
    padded[o:o + h, o:o + w] = xh
    windows = ee_windows(h, w, t)
    if args.max_tiles:
        windows = windows[:: max(1, len(windows) // args.max_tiles)][: args.max_tiles]
    probs = np.zeros((h, w, len(names)), np.float32)
    covered = np.zeros((h, w), bool)

    per_inst = len(json.dumps({"instances": [encode_instance(padded[:t + 2 * o, :t + 2 * o], bands)]}))
    batch = max(1, (args.max_payload - 100) // per_inst)
    print(f"{len(windows)} tiles of {t}+2x{o} px, {per_inst / 1e6:.2f} MB each, {batch} per request")
    t0, sent = time.time(), 0
    for i in range(0, len(windows), batch):
        ws = windows[i:i + batch]
        inst = [encode_instance(padded[r:r + t + 2 * o, c:c + t + 2 * o], bands) for r, c in ws]
        preds, nbytes, _ = post(args.url, inst, token)
        sent += nbytes
        for (r, c), p in zip(ws, preds):
            hh, ww = min(t, h - r), min(t, w - c)
            probs[r:r + hh, c:c + ww] = p[o:o + hh, o:o + ww]
            covered[r:r + hh, c:c + ww] = True
    elapsed = time.time() - t0
    keep = covered & (y != ignore)
    pred = probs.argmax(-1)
    s = scores(confusion_matrix(np.where(keep, y, ignore), pred, len(names), ignore), names)
    print(f"{len(windows)} tiles in {elapsed:.0f}s ({sent / 1e6:.0f} MB sent); scored {s['n_pixels']:,} pixels")
    print(f"EE-style tiling: OA {s['overall_accuracy']:.4f}  mF1 {s['macro_f1']:.4f}  mIoU {s['mean_iou']:.4f}")
    ref_path = Path(cfg["eval"]["metrics_dir"]) / f"{args.reference}.json"
    if ref_path.exists() and not args.max_tiles:
        split = next(sp for sp, regs in cfg["split"].items() if args.region in regs)
        r = json.loads(ref_path.read_text())[split]
        print(f"offline ({args.reference}, 128 px tiles, Hann blend): OA {r['overall_accuracy']:.4f}  "
              f"mF1 {r['macro_f1']:.4f}  mIoU {r['mean_iou']:.4f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"region": args.region, "url": args.url.split("?")[0],
                                              "tile": t, "overlap": o, "tiles": len(windows),
                                              "seconds": round(elapsed, 1), **s}, indent=2) + "\n")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "score"])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--url", required=True)
    ap.add_argument("--region", default="in_lafayette")
    ap.add_argument("--keras", help="trained best.keras (check mode)")
    ap.add_argument("--tile", type=int, default=64, help="EE inputTileSize")
    ap.add_argument("--overlap", type=int, default=16, help="EE inputOverlapSize (each side)")
    ap.add_argument("--max-payload", type=int, default=EE_MAX_PAYLOAD)
    ap.add_argument("--max-tiles", type=int, help="score only a spread-out subset of tiles")
    ap.add_argument("--reference", default="unet", help="offline metrics to compare against")
    ap.add_argument("--out", help="write score metrics JSON here")
    args = ap.parse_args()
    cfg = load_config(args.config)
    token = os.environ.get("ACCESS_TOKEN")
    raise SystemExit(cmd_check(args, cfg, token) if args.mode == "check" else cmd_score(args, cfg, token))


if __name__ == "__main__":
    main()
