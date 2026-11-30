"""Unit tests for the ETL logic on small synthetic rasters (no real data needed)."""
import csv
import json

import numpy as np
import pytest

import etl  # noqa: F401
import rasterio
from rasterio.transform import from_origin

from etl.chips import build, chip_region, grid_starts
from etl.config import expected_bands, feature_names
from etl.raster import clean_labels, read_region

DATA = {
    "features": ["b4", "b8", "ndvi"], "periods": ["p1"], "label_band": "label",
    "extra_bands": ["cdl"], "classes": {0: "other", 1: "corn", 2: "soybean"},
    "ignore_index": 255, "nodata_as_ignore": True,
}


def write_raster(path, x, y, names):
    bands = np.concatenate([x, y[None], np.zeros_like(y)[None]]).astype(np.int16)
    with rasterio.open(path, "w", driver="GTiff", width=x.shape[2], height=x.shape[1],
                       count=len(bands), dtype="int16", crs="EPSG:5070",
                       transform=from_origin(0, 0, 10, 10)) as dst:
        dst.write(bands)
        for i, n in enumerate(names, 1):
            dst.set_band_description(i, n)


def synthetic(h=40, w=40, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(1, 5000, size=(3, h, w)).astype(np.int16)
    y = rng.integers(0, 3, size=(h, w)).astype(np.int16)
    return x, y


# ---- grid ----

def test_grid_half_overlap_snaps_to_edge():
    s = grid_starts(1016, 128, 64)
    assert s[0] == 0 and s[-1] == 1016 - 128
    assert all(b - a == 64 for a, b in zip(s[:-2], s[1:-1]))


def test_grid_exact_fit_has_no_duplicate():
    assert grid_starts(256, 128, 64) == [0, 64, 128]


def test_grid_too_small():
    assert grid_starts(100, 128, 64) == []


# ---- labels ----

def test_clean_labels_remaps_nodata_and_unknown():
    x = np.ones((3, 2, 2), np.int16)
    x[:, 0, 0] = 0                          # no-data pixel, labelled 0 in raw export
    y = np.array([[0, 7], [1, 2]], np.int16)  # 7 is not a known class
    out = clean_labels(x, y, DATA)
    assert out.dtype == np.uint8
    assert out.tolist() == [[255, 255], [1, 2]]


def test_clean_labels_keeps_nodata_when_disabled():
    x = np.zeros((3, 1, 1), np.int16)
    out = clean_labels(x, np.zeros((1, 1), np.int16), {**DATA, "nodata_as_ignore": False})
    assert out.tolist() == [[0]]


def test_ndvi_zero_alone_is_not_nodata():
    x = np.array([[[100]], [[100]], [[0]]], np.int16)   # NDVI exactly 0 is valid
    assert clean_labels(x, np.ones((1, 1), np.int16), DATA).tolist() == [[1]]


# ---- chipping ----

def test_chip_filter_drops_mostly_ignore():
    x = np.ones((3, 8, 8), np.int16)
    y = np.zeros((8, 8), np.uint8)
    y[:, :5] = 255                                  # left chip 100% ignore, right ~25%
    kept, total = chip_region(x, y, size=4, stride=4, max_ignore_frac=0.5, ignore=255)
    assert total == 4
    assert sorted({c for _, c, _ in kept}) == [4]


def test_chip_filter_keeps_exactly_half():
    x = np.ones((3, 4, 4), np.int16)
    y = np.zeros((4, 4), np.uint8)
    y[:2] = 255
    kept, _ = chip_region(x, y, 4, 4, 0.5, 255)
    assert len(kept) == 1


# ---- extract ----

def test_read_region_selects_bands_by_name(tmp_path):
    x, y = synthetic()
    names = ["ndvi_p1", "b4_p1", "b8_p1", "label", "cdl"]      # shuffled order on disk
    write_raster(tmp_path / "r.tif", x[[2, 0, 1]], y, names)
    rx, ry = read_region(tmp_path / "r.tif", DATA)
    np.testing.assert_array_equal(rx, x)                     # returned in config order
    np.testing.assert_array_equal(ry, y)


def test_read_region_missing_band_raises(tmp_path):
    x, y = synthetic()
    write_raster(tmp_path / "r.tif", x, y, ["b4_p1", "b8_p1", "xx", "label", "cdl"])
    with pytest.raises(ValueError, match="ndvi_p1"):
        read_region(tmp_path / "r.tif", DATA)


# ---- end-to-end build ----

def test_build_region_split_and_train_only_stats(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    names = expected_bands(DATA)
    for i, reg in enumerate(["a", "b", "c"]):
        x, y = synthetic(seed=i)
        x += np.int16(1000 * i)              # distinct per-region means
        write_raster(raw / f"{reg}.tif", x, y, names)
    cfg = {
        "data": {**DATA, "raw_dir": str(raw), "file_pattern": "{region}.tif"},
        "chips": {"size": 16, "stride": 8, "max_ignore_frac": 0.5, "out_dir": str(tmp_path / "chips")},
        "split": {"train": ["a"], "val": ["b"], "test": ["c"]},
    }
    summary = build(cfg)

    out = tmp_path / "chips"
    for split, reg in [("train", "a"), ("val", "b"), ("test", "c")]:
        x = np.load(out / split / "x.npy")
        y = np.load(out / split / "y.npy")
        rows = list(csv.DictReader(open(out / split / "meta.csv")))
        assert x.shape == (16, 16, 16, 3) and y.shape == (16, 16, 16)    # 4x4 grid on 40px
        assert {r["region"] for r in rows} == {reg}
        assert summary[split]["n_chips"] == 16

    stats = json.loads((out / "stats.json").read_text())
    assert stats["bands"] == feature_names(DATA)
    # train region "a" has values in [1, 5000): mean ~2500, unaffected by b/c offsets
    assert all(2000 < m < 3000 for m in stats["mean"])


# ---- Earth Engine-style tiling ----

def test_ee_windows_cover_every_pixel_once():
    from evaluation.predict import ee_windows
    h, w, t = 130, 97, 32
    hits = np.zeros((h, w), int)
    for r, c in ee_windows(h, w, t):
        hits[r:r + t, c:c + t] += 1
    assert (hits == 1).all()
