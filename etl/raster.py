"""Extract + transform: read a region raster and clean its labels."""
import numpy as np
import rasterio

from .config import feature_names


def read_region(path, data_cfg):
    """Return (x, y): x int16 (C, H, W) feature bands by name, y raw label band (H, W)."""
    with rasterio.open(path) as src:
        names = list(src.descriptions)
        missing = [n for n in feature_names(data_cfg) + [data_cfg["label_band"]] if n not in names]
        if missing:
            raise ValueError(f"{path}: missing bands {missing}")
        x = src.read([names.index(n) + 1 for n in feature_names(data_cfg)])
        y = src.read(names.index(data_cfg["label_band"]) + 1)
    return x, y


def nodata_mask(x):
    """Pixels with no imagery: every feature band is 0."""
    return (x == 0).all(axis=0)


def clean_labels(x, y, data_cfg):
    """Map unknown label values (and no-data pixels if configured) to ignore_index -> uint8."""
    ignore = data_cfg["ignore_index"]
    y = y.astype(np.int32, copy=True)
    y[~np.isin(y, list(data_cfg["classes"].keys()))] = ignore
    if data_cfg.get("nodata_as_ignore", True):
        y[nodata_mask(x)] = ignore
    return y.astype(np.uint8)
