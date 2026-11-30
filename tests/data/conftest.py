"""Shared fixtures for checks that run against the real (DVC-tracked) data.

Data tests skip when the data has not been pulled. Set REQUIRE_DATA=1 (DVC
pipeline, CI data job) to turn those skips into failures.
"""
import os
from functools import lru_cache
from pathlib import Path

import pytest

import etl  # noqa: F401  (PROJ fix must run before rasterio is imported)
from etl.config import load_config, region_path, split_regions
from etl.raster import clean_labels, nodata_mask, read_region

ROOT = Path(__file__).resolve().parents[2]
CFG = load_config(ROOT / "config" / "unet.yaml")
REGIONS = [r for _, r in split_regions(CFG)]
SPLITS = list(CFG["split"])
REQUIRE_DATA = os.environ.get("REQUIRE_DATA") == "1"


def need(path):
    """Skip (or fail with REQUIRE_DATA=1) if a data path is absent."""
    if not path.exists():
        msg = f"{path.relative_to(ROOT)} not found; run `dvc pull` (or `dvc repro`)"
        pytest.fail(msg) if REQUIRE_DATA else pytest.skip(msg)
    return path


def raw_path(region):
    return ROOT / region_path(CFG["data"], region)


@lru_cache(maxsize=None)
def load_raw(region):
    """(x, y_raw, y_clean, valid) for a region, loaded once per session."""
    x, y_raw = read_region(need(raw_path(region)), CFG["data"])
    return x, y_raw, clean_labels(x, y_raw, CFG["data"]), ~nodata_mask(x)


@pytest.fixture(scope="session")
def cfg():
    return CFG
