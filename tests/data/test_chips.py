"""Checks on the chip dataset (data/chips) produced by `python -m etl.chips`."""
import csv
import json
import warnings
from functools import lru_cache

import numpy as np
import pytest

from etl.config import feature_names

from .conftest import CFG, ROOT, SPLITS, load_raw, need

pytestmark = pytest.mark.data
D, CH = CFG["data"], CFG["chips"]
IGNORE, SIZE, STRIDE = D["ignore_index"], CH["size"], CH["stride"]
OUT = ROOT / CH["out_dir"]


@lru_cache(maxsize=None)
def load_split(split):
    d = need(OUT / split)
    x = np.load(need(d / "x.npy"), mmap_mode="r")
    y = np.load(need(d / "y.npy"), mmap_mode="r")
    with open(need(d / "meta.csv")) as f:
        meta = [(r["region"], int(r["row"]), int(r["col"])) for r in csv.DictReader(f)]
    return x, y, meta


@pytest.mark.parametrize("split", SPLITS)
def test_shapes_and_dtypes(split):
    x, y, meta = load_split(split)
    n = len(meta)
    assert n > 0, "split has no chips"
    assert x.shape == (n, SIZE, SIZE, len(feature_names(D))) and x.dtype == np.int16
    assert y.shape == (n, SIZE, SIZE) and y.dtype == np.uint8


@pytest.mark.parametrize("split", SPLITS)
def test_regions_match_config(split):
    _, _, meta = load_split(split)
    assert sorted({m[0] for m in meta}) == sorted(CFG["split"][split]), \
        "chip regions differ from config (stale chips, or a region produced no chips)"


def test_no_region_leakage_between_splits():
    owner = {}
    for split in SPLITS:
        for reg in {m[0] for m in load_split(split)[2]}:
            assert reg not in owner, f"{reg!r} has chips in {owner[reg]!r} and {split!r}"
            owner[reg] = split


@pytest.mark.parametrize("split", SPLITS)
def test_label_values(split):
    _, y, _ = load_split(split)
    bad = sorted(set(np.unique(y).tolist()) - set(D["classes"]) - {IGNORE})
    assert not bad, f"unexpected label values {bad}"


@pytest.mark.parametrize("split", SPLITS)
def test_ignore_fraction_limit(split):
    _, y, _ = load_split(split)
    frac = (np.asarray(y) == IGNORE).mean(axis=(1, 2))
    assert frac.max() <= CH["max_ignore_frac"], f"{int((frac > CH['max_ignore_frac']).sum())} chips over limit"


@pytest.mark.parametrize("split", SPLITS)
def test_nodata_is_ignored(split):
    x, y, _ = load_split(split)
    leaked = int((((np.asarray(x) == 0).all(axis=-1)) & (np.asarray(y) != IGNORE)).sum())
    assert leaked == 0, f"{leaked} no-data pixels carry a class label"


@pytest.mark.parametrize("split", SPLITS)
def test_offsets_on_grid_and_in_bounds(split):
    _, _, meta = load_split(split)
    for reg, r, c in meta:
        x, *_ = load_raw(reg)
        _, h, w = x.shape
        assert 0 <= r <= h - SIZE and 0 <= c <= w - SIZE, f"{reg} chip ({r},{c}) out of bounds"
        assert r % STRIDE == 0 or r == h - SIZE, f"{reg} row {r} off the stride grid"
        assert c % STRIDE == 0 or c == w - SIZE, f"{reg} col {c} off the stride grid"


@pytest.mark.parametrize("split", SPLITS)
def test_chips_match_raw_windows(split):
    """Spot-check that chips are exact windows of the source raster (no misalignment)."""
    x, y, meta = load_split(split)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(meta), size=min(10, len(meta)), replace=False):
        reg, r, c = meta[i]
        rx, _, ry, _ = load_raw(reg)
        np.testing.assert_array_equal(x[i], np.moveaxis(rx[:, r:r + SIZE, c:c + SIZE], 0, -1))
        np.testing.assert_array_equal(y[i], ry[r:r + SIZE, c:c + SIZE])


@pytest.mark.parametrize("split", SPLITS)
def test_all_classes_present(split):
    _, y, _ = load_split(split)
    present = set(np.unique(y).tolist())
    missing = [n for k, n in D["classes"].items() if k not in present]
    if split == "train":
        assert not missing, f"train split lacks classes {missing}"
    elif missing:
        warnings.warn(f"{split} split lacks classes {missing}")


def test_normalisation_stats():
    stats = json.loads(need(OUT / "stats.json").read_text())
    assert stats["bands"] == feature_names(D)
    mean, std = np.array(stats["mean"]), np.array(stats["std"])
    assert np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()
