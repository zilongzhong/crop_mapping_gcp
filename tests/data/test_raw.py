"""Checks on the raw region rasters (data/raw). Run before chipping."""
import json
import warnings

import numpy as np
import pytest
import rasterio
from rasterio.warp import transform_bounds

from etl.config import expected_bands, feature_names

from .conftest import CFG, REGIONS, ROOT, load_raw, need, raw_path

pytestmark = pytest.mark.data
D, C = CFG["data"], CFG["checks"]
FEATS = feature_names(D)
NDVI_IDX = [i for i, n in enumerate(FEATS) if n.startswith("ndvi_")]
REFL_IDX = [i for i in range(len(FEATS)) if i not in NDVI_IDX]


def _meta(region):
    with rasterio.open(need(raw_path(region))) as s:
        return s.profile, list(s.descriptions), s.bounds, s.crs, s.res


# ---------- split / AOI config ----------

def test_split_has_train_val_test(cfg):
    assert {"train", "val", "test"} <= set(cfg["split"]), "split must define train, val and test"
    for split, regions in cfg["split"].items():
        assert regions, f"split {split!r} is empty"


def test_no_region_in_two_splits(cfg):
    seen = {}
    for split, regions in cfg["split"].items():
        for r in regions:
            assert r not in seen, f"{r!r} is in both {seen[r]!r} and {split!r} (spatial leakage)"
            seen[r] = split


def _aoi():
    gj = json.loads(need(ROOT / D["regions_file"]).read_text())
    return {f["properties"]["name"]: f["geometry"]["coordinates"][0] for f in gj["features"]}


def test_split_regions_defined_in_geojson():
    aoi = _aoi()
    missing = [r for r in REGIONS if r not in aoi]
    assert not missing, f"regions not in {D['regions_file']}: {missing}"
    unused = sorted(set(aoi) - set(REGIONS))
    if unused:
        warnings.warn(f"regions in geojson but in no split: {unused}")


# ---------- per-region raster contract ----------

@pytest.mark.parametrize("region", REGIONS)
def test_band_names_and_order(region):
    _, names, *_ = _meta(region)
    assert names == expected_bands(D), f"band descriptions differ from contract:\n{names}"


@pytest.mark.parametrize("region", REGIONS)
def test_dtype(region):
    prof, *_ = _meta(region)
    assert prof["dtype"] == C["dtype"]


@pytest.mark.parametrize("region", REGIONS)
def test_crs(region):
    *_, crs, _ = _meta(region)
    assert crs is not None and f"EPSG:{crs.to_epsg()}" == C["crs"], f"CRS is {crs}"


@pytest.mark.parametrize("region", REGIONS)
def test_resolution(region):
    *_, res = _meta(region)
    assert np.allclose(np.abs(res), C["resolution"]), f"pixel size {res}"


@pytest.mark.parametrize("region", REGIONS)
def test_raster_larger_than_chip(region):
    prof, *_ = _meta(region)
    size = CFG["chips"]["size"]
    assert prof["height"] >= size and prof["width"] >= size


@pytest.mark.parametrize("region", REGIONS)
def test_raster_covers_aoi(region):
    _, _, bounds, crs, _ = _meta(region)
    w, s, e, n = transform_bounds(crs, "EPSG:4326", *bounds)
    ring = np.array(_aoi()[region])
    pw, ps, pe, pn = ring[:, 0].min(), ring[:, 1].min(), ring[:, 0].max(), ring[:, 1].max()
    inter = max(0, min(e, pe) - max(w, pw)) * max(0, min(n, pn) - max(s, ps))
    cov = inter / ((pe - pw) * (pn - ps))
    assert cov >= C["min_aoi_coverage"], f"raster covers only {cov:.1%} of its AOI polygon"


# ---------- per-region values ----------

@pytest.mark.parametrize("region", REGIONS)
def test_label_values_allowed(region):
    _, y_raw, _, _ = load_raw(region)
    allowed = set(D["classes"]) | {D["ignore_index"]}
    bad = sorted(set(np.unique(y_raw).tolist()) - allowed)
    assert not bad, f"unexpected label values {bad}"


@pytest.mark.parametrize("region", REGIONS)
def test_nodata_fraction(region):
    _, _, _, valid = load_raw(region)
    frac = 1 - valid.mean()
    assert frac <= C["max_nodata_frac"], f"{frac:.1%} of the scene has no imagery"


@pytest.mark.parametrize("region", REGIONS)
def test_nodata_pixels_not_labelled(region):
    """Known export issue: no-data corners carry label 0. Fine only if remapped."""
    _, y_raw, _, valid = load_raw(region)
    frac = float(((~valid) & (y_raw != D["ignore_index"])).mean())
    if frac == 0:
        return
    assert D.get("nodata_as_ignore", True), f"{frac:.1%} no-data pixels are labelled; set nodata_as_ignore"
    warnings.warn(f"{region}: {frac:.1%} no-data pixels labelled in raw export; remapped to ignore")


@pytest.mark.parametrize("region", REGIONS)
def test_no_partial_nodata(region):
    x, _, _, valid = load_raw(region)
    partial = float(((x[REFL_IDX] == 0).any(0) & valid).mean())
    assert partial <= C["max_out_of_range_frac"], f"{partial:.2%} pixels have some reflectance bands = 0"


@pytest.mark.parametrize("region", REGIONS)
def test_ndvi_range(region):
    x, _, _, valid = load_raw(region)
    lo, hi = C["ndvi_range"]
    v = x[NDVI_IDX][:, valid]
    assert v.min() >= lo and v.max() <= hi, f"NDVI outside [{lo}, {hi}]: {v.min()}..{v.max()}"


@pytest.mark.parametrize("region", REGIONS)
def test_reflectance_range(region):
    x, _, _, valid = load_raw(region)
    lo, hi = C["reflectance_range"]
    v = x[REFL_IDX][:, valid]
    oor = float(((v < lo) | (v > hi)).mean())
    assert v.min() >= lo, f"negative reflectance (min {v.min()})"
    if oor > C["max_out_of_range_frac"]:
        warnings.warn(f"{region}: {oor:.3%} reflectance values > {hi} (clouds / saturation?)")


@pytest.mark.parametrize("region", REGIONS)
def test_ndvi_consistent_with_red_nir(region):
    """Catches shuffled or mislabelled bands: stored NDVI must equal (B8-B4)/(B8+B4)."""
    x, _, _, valid = load_raw(region)
    for p in D["periods"]:
        b4, b8, nd = (x[FEATS.index(f"{b}_{p}")][valid].astype(np.float64) for b in ("b4", "b8", "ndvi"))
        den = b8 + b4
        ok = den > 0
        err = np.abs((b8[ok] - b4[ok]) / den[ok] * 1e4 - nd[ok])
        assert np.percentile(err, 99) < 50, f"{p}: NDVI inconsistent with B4/B8 (p99 err {np.percentile(err, 99):.0f})"


@pytest.mark.parametrize("region", REGIONS)
def test_no_constant_band(region):
    x, _, _, valid = load_raw(region)
    stds = x[:, valid].std(axis=1)
    flat = [FEATS[i] for i in np.where(stds == 0)[0]]
    assert not flat, f"constant bands: {flat}"


@pytest.mark.parametrize("region", REGIONS)
def test_class_balance(region):
    _, _, y, _ = load_raw(region)
    lab = y[y != D["ignore_index"]]
    assert lab.size > 0, "no labelled pixels"
    for k, name in D["classes"].items():
        frac = float((lab == k).mean())
        if frac < C["min_class_frac"]:
            warnings.warn(f"{region}: class {name!r} is only {frac:.2%} of labelled pixels")
