"""Ingest the exported region rasters into Earth Engine as assets, server-side from the
versioned GCS copy (cloud/datasets.json), so the Earth Engine map and the parity check
use exactly the training-time inputs.

    projects/<project>/assets/cropmap/cornbelt_<region>_2024   (23 bands: 21 features, label, cdl)

Uses your gcloud application-default login (`gcloud auth application-default login`), and
needs the Cloud project registered for Earth Engine.
Usage: python ee/upload_assets.py [--regions in_lafayette ...] [--wait]
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import ee
import google.auth
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCOPES = ["https://www.googleapis.com/auth/cloud-platform", "https://www.googleapis.com/auth/earthengine"]


def band_names(data_cfg):
    feats = [f"{f}_{p}" for p in data_cfg["periods"] for f in data_cfg["features"]]
    return feats + [data_cfg["label_band"]] + list(data_cfg.get("extra_bands", []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="+")
    ap.add_argument("--wait", action="store_true", help="wait for ingestion tasks to finish")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config" / "unet.yaml").read_text())
    ds = json.loads((ROOT / "cloud" / "datasets.json").read_text())["raw"]
    project = subprocess.run(["gcloud", "config", "get-value", "project"], capture_output=True, text=True).stdout.strip()
    creds, _ = google.auth.default(scopes=SCOPES)
    ee.Initialize(creds, project=project)

    folder = f"projects/{project}/assets/cropmap"
    try:
        ee.data.getAsset(folder)
    except ee.EEException:
        ee.data.createAsset({"type": "FOLDER"}, folder)
        print(f"created folder {folder}")

    regions = args.regions or [r for regs in cfg["split"].values() for r in regs]
    bands = band_names(cfg["data"])
    categorical = {cfg["data"]["label_band"], *cfg["data"].get("extra_bands", [])}
    tasks = []
    for region in regions:
        name = cfg["data"]["file_pattern"].format(region=region)          # cornbelt_<region>_2024.tif
        asset = f"{folder}/{Path(name).stem}"
        try:
            ee.data.getAsset(asset)
            print(f"{asset}: exists, skipping")
            continue
        except ee.EEException:
            pass
        manifest = {
            "name": asset,
            "tilesets": [{"id": "raw", "sources": [{"uris": [f"{ds['gs']}/{name}"]}]}],
            "bands": [{"id": b, "tilesetId": "raw", "tilesetBandIndex": i,
                       "pyramidingPolicy": "MODE" if b in categorical else "MEAN"} for i, b in enumerate(bands)],
            "properties": {"region": region, "dvc_md5": ds["dvc_md5"], "source": f"{ds['gs']}/{name}"},
        }
        resp = ee.data.startIngestion(ee.data.newTaskId()[0], manifest)   # arg is an idempotency key
        task_id = resp["id"]                                              # EE's own task id, for status
        tasks.append((task_id, asset))
        print(f"{asset}: ingestion started ({task_id})")

    while args.wait and tasks:
        time.sleep(15)
        pending = []
        for task_id, asset in tasks:
            st = ee.data.getTaskStatus(task_id)[0]
            if st["state"] in ("COMPLETED", "SUCCEEDED"):
                print(f"{asset}: ready")
            elif st["state"] in ("FAILED", "CANCELLED", "UNKNOWN"):
                raise SystemExit(f"{asset}: {st['state']} {st.get('error_message', '')}")
            else:
                pending.append((task_id, asset))
        tasks = pending


if __name__ == "__main__":
    main()
