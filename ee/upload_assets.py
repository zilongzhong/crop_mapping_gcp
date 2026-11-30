"""Ingest rasters into Earth Engine as assets, server-side from GCS.

Default: the exported region rasters (versioned copy from cloud/datasets.json), so the Earth
Engine map and the parity check use exactly the training-time inputs:
    projects/<project>/assets/cropmap/cornbelt_<region>_2024   (21 features, label, cdl)
With --maps: precomputed prediction maps (models/predict_regions.py) for the static demo:
    projects/<project>/assets/cropmap/pred_<model>_<alias>_<region>   (class, confidence; 255 = no data)

Uses your gcloud application-default login and needs the project registered for Earth Engine.
Usage: python ee/upload_assets.py [--regions ...] [--wait]
       python ee/upload_assets.py --maps gs://<bucket>/predictions/unet/0.2.0 --alias v0-2-0 --wait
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


def exists(asset):
    try:
        ee.data.getAsset(asset)
        return True
    except ee.EEException:
        return False


def ingest(asset, uri, bands, properties):
    """Start one ingestion; returns EE's task id (the request id is only an idempotency key)."""
    manifest = {"name": asset, "tilesets": [{"id": "t", "sources": [{"uris": [uri]}]}],
                "bands": [{"tilesetId": "t", **b} for b in bands], "properties": properties}
    task_id = ee.data.startIngestion(ee.data.newTaskId()[0], manifest)["id"]
    print(f"{asset}: ingestion started ({task_id})")
    return task_id


def wait(tasks):
    while tasks:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="+")
    ap.add_argument("--maps", help="gs:// folder with pred_<region>.tif (prediction maps)")
    ap.add_argument("--model", default="unet")
    ap.add_argument("--alias", help="registry alias of the maps' model, e.g. v0-2-0")
    ap.add_argument("--wait", action="store_true", help="wait for ingestion tasks to finish")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config" / "unet.yaml").read_text())
    project = subprocess.run(["gcloud", "config", "get-value", "project"], capture_output=True, text=True).stdout.strip()
    creds, _ = google.auth.default(scopes=SCOPES)
    ee.Initialize(creds, project=project)

    folder = f"projects/{project}/assets/cropmap"
    if not exists(folder):
        ee.data.createAsset({"type": "FOLDER"}, folder)
        print(f"created folder {folder}")

    regions = args.regions or [r for regs in cfg["split"].values() for r in regs]
    tasks = []
    if args.maps:
        if not args.alias:
            raise SystemExit("--maps needs --alias (e.g. v0-2-0)")
        bands = [{"id": "class", "tilesetBandIndex": 0, "pyramidingPolicy": "MODE",
                  "missingData": {"values": [255]}},
                 {"id": "confidence", "tilesetBandIndex": 1, "pyramidingPolicy": "MEAN",
                  "missingData": {"values": [255]}}]
        for region in regions:
            asset = f"{folder}/pred_{args.model}_{args.alias}_{region}"
            if exists(asset):
                print(f"{asset}: exists, skipping")
                continue
            uri = f"{args.maps.rstrip('/')}/pred_{region}.tif"
            props = {"region": region, "model": args.model, "alias": args.alias, "source": uri,
                     "classes": "0 other, 1 corn, 2 soybean", "confidence": "max probability x 100"}
            tasks.append((ingest(asset, uri, bands, props), asset))
    else:
        ds = json.loads((ROOT / "cloud" / "datasets.json").read_text())["raw"]
        names = band_names(cfg["data"])
        categorical = {cfg["data"]["label_band"], *cfg["data"].get("extra_bands", [])}
        bands = [{"id": b, "tilesetBandIndex": i, "pyramidingPolicy": "MODE" if b in categorical else "MEAN"}
                 for i, b in enumerate(names)]
        for region in regions:
            name = cfg["data"]["file_pattern"].format(region=region)          # cornbelt_<region>_2024.tif
            asset = f"{folder}/{Path(name).stem}"
            if exists(asset):
                print(f"{asset}: exists, skipping")
                continue
            props = {"region": region, "dvc_md5": ds["dvc_md5"], "source": f"{ds['gs']}/{name}"}
            tasks.append((ingest(asset, f"{ds['gs']}/{name}", bands, props), asset))
    if args.wait:
        wait(tasks)


if __name__ == "__main__":
    main()
