"""Submit U-Net + Attention U-Net training to Vertex AI: one custom job on one Spot GPU
(the project's Spot quota in us-central1 is 1 T4 / 1 V100, so the models train in sequence).

Usage:
    python cloud/submit_train.py --image-tag TAG [--gpu T4|V100] [--models unet attention_unet]

Inputs come from cloud/datasets.json (written by cloud/stage_data.py) through the
/gcs/<bucket> mount. Outputs land in gs://<bucket>/runs/<run_id>/; fetch them with
cloud/fetch_run.py <run_id>.
"""
import argparse
import datetime as dt
import json
import subprocess
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGION, REPO, IMAGE_NAME = "us-central1", "cropmap", "unet-train"
GPUS = {"T4": ("NVIDIA_TESLA_T4", "n1-standard-8"), "V100": ("NVIDIA_TESLA_V100", "n1-standard-8")}


def sh(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-tag", required=True)
    ap.add_argument("--gpu", choices=GPUS, default="T4")
    ap.add_argument("--models", nargs="+", default=["unet", "attention_unet"])
    ap.add_argument("--timeout-hours", type=float, default=2.0)
    args = ap.parse_args()

    project = sh("gcloud", "config", "get-value", "project")
    ds = json.loads((ROOT / "cloud" / "datasets.json").read_text())
    bucket = ds["chips"]["gs"].split("/")[2]
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S") + f"-{args.gpu.lower()}"
    out = f"gs://{bucket}/runs/{run_id}"
    image = f"{REGION}-docker.pkg.dev/{project}/{REPO}/{IMAGE_NAME}:{args.image_tag}"
    accelerator, machine = GPUS[args.gpu]

    spec = {
        "workerPoolSpecs": [{
            "machineSpec": {"machineType": machine, "acceleratorType": accelerator, "acceleratorCount": 1},
            "replicaCount": 1,
            "diskSpec": {"bootDiskType": "pd-ssd", "bootDiskSizeGb": 100},
            "containerSpec": {
                "imageUri": image,
                "args": ["train", "--models", *args.models,
                         "--chips-dir", ds["chips"]["fuse"], "--raw-dir", ds["raw"]["fuse"],
                         "--out-dir", out, "--run-id", run_id],
                "env": [{"name": "IMAGE_URI", "value": image}],
            },
        }],
        "scheduling": {"strategy": "SPOT", "timeout": f"{int(args.timeout_hours * 3600)}s"},
    }
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(spec, f)
    job = sh("gcloud", "ai", "custom-jobs", "create", f"--region={REGION}",
             f"--display-name=unet-{run_id}", f"--config={f.name}",
             "--labels=project=cropmap,gpu=" + args.gpu.lower(), "--format=value(name)")
    print(json.dumps({"job": job, "run_id": run_id, "out": out, "image": image,
                      "gpu": args.gpu, "models": args.models}, indent=2))


if __name__ == "__main__":
    main()
