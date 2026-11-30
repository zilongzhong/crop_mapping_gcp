"""Fetch a Vertex training run's results.

    reports/metrics/<model>.json (+ .confusion.json)   <- runs/<run_id>/<model>/metrics*.json
    artifacts/runs/<run_id>/<model>/                   <- history.csv, pred_*.tif (+ model with --with-model)

The metrics files are committed to git, so the model gate (tests/models) runs in CI.
Usage: python cloud/fetch_run.py RUN_ID [--with-model]
"""
import argparse
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def cp(src, dst, recursive=False):
    cmd = ["gcloud", "storage", "cp", "--quiet", *(["--recursive"] if recursive else []), src, str(dst)]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--with-model", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config" / "unet.yaml").read_text())
    ds = json.loads((ROOT / "cloud" / "datasets.json").read_text())
    run = f"gs://{ds['chips']['gs'].split('/')[2]}/runs/{args.run_id}"
    metrics_dir = ROOT / cfg["eval"]["metrics_dir"]
    listing = subprocess.run(["gcloud", "storage", "ls", f"{run}/"], check=True,
                             capture_output=True, text=True).stdout.split()
    present = [m for m in cfg["eval"]["must_beat"]["models"] if f"{run}/{m}/" in listing]
    print(f"models in run: {present}")
    for model in present:
        local = ROOT / "artifacts" / "runs" / args.run_id / model
        local.mkdir(parents=True, exist_ok=True)
        cp(f"{run}/{model}/metrics.json", metrics_dir / f"{model}.json")
        cp(f"{run}/{model}/metrics.confusion.json", metrics_dir / f"{model}.confusion.json")
        files = ("metrics.json", "pred_*.tif") + (() if model == "ensemble" else ("history.csv",))
        for f in files:
            cp(f"{run}/{model}/{f}", local)
        if args.with_model and model != "ensemble":
            cp(f"{run}/{model}/saved_model", local, recursive=True)
            cp(f"{run}/{model}/best.keras", local)
        print(f"{model}: metrics -> {metrics_dir / (model + '.json')}, files -> {local}")
    cp(f"{run}/run_info.json", ROOT / "artifacts" / "runs" / args.run_id)


if __name__ == "__main__":
    main()
