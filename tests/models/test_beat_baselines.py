"""Model gate: every model must be scored on the same pixels, and each U-Net
must beat every baseline on the headline split (Indiana).

Reads only reports/metrics/*.json (committed to git), so it runs in CI without data.
Model metrics that do not exist yet are skipped; set REQUIRE_MODELS=1 to fail instead.
"""
import json
import math
import os
from pathlib import Path

import pytest

from etl.config import load_config

ROOT = Path(__file__).resolve().parents[2]
CFG = load_config(ROOT / "config" / "unet.yaml")
EV = CFG["eval"]
GATE = EV["must_beat"]
SPLIT = GATE["split"]
METRICS_DIR = ROOT / EV["metrics_dir"]
CLASSES = list(CFG["data"]["classes"].values())


def load(name, required=True):
    p = METRICS_DIR / f"{name}.json"
    if not p.exists():
        msg = f"{p.relative_to(ROOT)} missing; run `dvc repro`"
        if required:
            pytest.fail(msg)
        pytest.skip(msg)
    return json.loads(p.read_text())


def scored_models():
    return sorted(p.stem for p in METRICS_DIR.glob("*.json") if not p.stem.endswith(".confusion"))


@pytest.mark.parametrize("baseline", GATE["baselines"])
def test_baseline_metrics_well_formed(baseline):
    m = load(baseline)
    for split in EV["splits"]:
        s = m[split]
        assert s["regions"] == CFG["split"][split], f"{split} scored on wrong regions"
        assert list(s["per_class"]) == CLASSES
        for k in ("overall_accuracy", "macro_f1", "mean_iou"):
            assert 0.0 <= s[k] <= 1.0, f"{split} {k} = {s[k]}"


def test_all_models_scored_on_same_pixels():
    models = scored_models()
    ref = load(models[0]) if models else pytest.fail("no metrics found")
    for name in models[1:]:
        m = load(name)
        for split in EV["splits"]:
            assert m[split]["regions"] == ref[split]["regions"], f"{name} {split} regions differ"
            assert m[split]["n_pixels"] == ref[split]["n_pixels"], f"{name} {split} pixel count differs"
            sup = {c: m[split]["per_class"][c]["support"] for c in CLASSES}
            ref_sup = {c: ref[split]["per_class"][c]["support"] for c in CLASSES}
            assert sup == ref_sup, f"{name} {split} class supports differ: {sup} vs {ref_sup}"


def test_majority_accuracy_equals_majority_share():
    m = load("majority")
    s = m[SPLIT]
    cls = m["train_info"]["majority_class"]
    assert s["overall_accuracy"] == pytest.approx(s["per_class"][cls]["support"] / s["n_pixels"], abs=1e-6)


def test_random_forest_beats_majority():
    """Sanity check of the pipeline itself: a trained pixel model must beat a constant."""
    rf, maj = load("random_forest")[SPLIT], load("majority")[SPLIT]
    for k in GATE["metrics"]:
        assert rf[k] > maj[k], f"random_forest {k} {rf[k]:.4f} <= majority {maj[k]:.4f}"


@pytest.mark.parametrize("baseline", GATE["baselines"])
@pytest.mark.parametrize("model", GATE["models"])
def test_model_beats_baseline(model, baseline):
    m = load(model, required=os.environ.get("REQUIRE_MODELS") == "1")[SPLIT]
    b = load(baseline)[SPLIT]
    worse = [f"{k}: {m[k]:.4f} <= {b[k]:.4f}" for k in GATE["metrics"]
             if math.isnan(m[k]) or not m[k] > b[k]]
    assert not worse, f"{model} does not beat {baseline} on {SPLIT}: " + "; ".join(worse)
