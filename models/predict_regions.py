"""Precompute prediction maps of one trained model for every region, for the static
Earth Engine demo (no endpoint needed to view them).

Each region gets a 2-band uint8 GeoTIFF on the region raster's grid:
  class       0 other, 1 corn, 2 soybean, 255 no data
  confidence  max softmax probability x 100 (0-100), 255 no data
Inference is the offline one used for the reported metrics (128 px tiles, stride 64, Hann
blending), whose maps match the endpoint's Earth Engine output (see `make parity`).

Runs in the training image:
  python -m models.predict_regions --model artifacts/runs/<RUN>/unet/best.keras \
      --out artifacts/maps/unet/0.2.0
"""
import argparse
from pathlib import Path

import numpy as np

import etl  # noqa: F401  (PROJ fix before rasterio)
import rasterio
from etl.config import DEFAULT_CONFIG, load_config, region_path
from etl.raster import nodata_mask, read_region
from evaluation.predict import predict_raster


def main():
    import tensorflow as tf

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    d, p = cfg["data"], cfg["predict"]
    k = len(d["classes"])
    net = tf.keras.models.load_model(args.model, compile=False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for region in [r for regs in cfg["split"].values() for r in regs]:
        path = region_path(d, region)
        x, _ = read_region(path, d)
        prob = predict_raster(lambda b: net(b, training=False), x, k, p["tile"], p["stride"], p["batch_size"])
        cls = prob.argmax(-1).astype(np.uint8)
        conf = np.round(prob.max(-1) * 100).astype(np.uint8)
        nodata = nodata_mask(x)
        cls[nodata] = 255
        conf[nodata] = 255
        with rasterio.open(path) as ref:
            profile = {"driver": "GTiff", "height": ref.height, "width": ref.width, "count": 2, "dtype": "uint8",
                       "crs": ref.crs, "transform": ref.transform, "nodata": 255, "compress": "lzw"}
        dst_path = out / f"pred_{region}.tif"
        with rasterio.open(dst_path, "w", **profile) as dst:
            dst.write(np.stack([cls, conf]))
            dst.set_band_description(1, "class")
            dst.set_band_description(2, "confidence")
        shares = np.bincount(cls[~nodata].ravel(), minlength=k)[:k] / max((~nodata).sum(), 1)
        print(f"{region}: {dst_path} class shares {dict(zip(d['classes'].values(), shares.round(3).tolist()))}")


if __name__ == "__main__":
    main()
