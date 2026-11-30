"""Full-raster inference with overlapping tiles, and writing prediction GeoTIFFs."""
import numpy as np
import rasterio

from etl.chips import grid_starts


def blend_window(tile):
    """2D Hann window (never zero) so tile centres outweigh tile edges when blending."""
    w = np.hanning(tile + 2)[1:-1]
    return (np.outer(w, w) + 1e-3).astype(np.float32)


def predict_raster(predict_batch, x_chw, n_classes, tile=128, stride=64, batch_size=32):
    """Class probabilities (H, W, K) for a whole raster.

    predict_batch: (B, tile, tile, C) float32 -> (B, tile, tile, K) probabilities.
    Tiles follow the chip grid (last tile snapped to the edge), so every pixel is covered.
    """
    _, h, w = x_chw.shape
    xh = np.moveaxis(x_chw, 0, -1).astype(np.float32)
    acc = np.zeros((h, w, n_classes), np.float32)
    wsum = np.zeros((h, w), np.float32)
    win = blend_window(tile)
    coords = [(r, c) for r in grid_starts(h, tile, stride) for c in grid_starts(w, tile, stride)]
    if not coords:
        raise ValueError(f"raster {h}x{w} smaller than tile {tile}")
    for i in range(0, len(coords), batch_size):
        cs = coords[i:i + batch_size]
        probs = np.asarray(predict_batch(np.stack([xh[r:r + tile, c:c + tile] for r, c in cs])))
        for (r, c), p in zip(cs, probs):
            acc[r:r + tile, c:c + tile] += p * win[..., None]
            wsum[r:r + tile, c:c + tile] += win
    return acc / wsum[..., None]


def write_prediction(path, labels, reference_path, nodata=255):
    """Write a uint8 class map with the georeferencing of `reference_path`."""
    with rasterio.open(reference_path) as ref:
        profile = {"driver": "GTiff", "height": ref.height, "width": ref.width, "count": 1,
                   "dtype": "uint8", "crs": ref.crs, "transform": ref.transform,
                   "nodata": nodata, "compress": "lzw"}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(labels.astype(np.uint8), 1)


def ee_windows(h, w, tile):
    """Top-left corners of Earth Engine-style output tiles: a non-overlapping grid of
    `tile` px covering the raster (EE adds inputOverlapSize around each and keeps the centre)."""
    return [(r, c) for r in range(0, h, tile) for c in range(0, w, tile)]
