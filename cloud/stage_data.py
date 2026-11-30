"""Publish the DVC-tracked raw rasters and chips as plain, versioned GCS folders
that a Vertex AI job can read through /gcs/<bucket>/...

Copies are server-side from the DVC remote (nothing is uploaded from this machine):
    gs://<bucket>/datasets/raw/<md5>/...     from data/raw.dvc
    gs://<bucket>/datasets/chips/<md5>/...   from dvc.lock (make_chips)
The folder name is the DVC directory hash, so a dataset version can never be overwritten.
Writes cloud/datasets.json for cloud/submit_train.py.

Usage: python cloud/stage_data.py
"""
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def remote_url():
    cfg = (ROOT / ".dvc" / "config").read_text()
    for line in cfg.splitlines():
        if line.strip().startswith("url"):
            return line.split("=", 1)[1].strip().rstrip("/")
    raise SystemExit("no DVC remote url in .dvc/config")


def dir_hash(name):
    if name == "raw":
        out = yaml.safe_load((ROOT / "data" / "raw.dvc").read_text())["outs"][0]
    else:
        lock = yaml.safe_load((ROOT / "dvc.lock").read_text())
        out = next(o for o in lock["stages"]["make_chips"]["outs"] if o["path"] == "data/chips")
    return out["md5"]                       # e.g. "13b7...e00e.dir"


def manifest(md5_dir):
    p = ROOT / ".dvc" / "cache" / "files" / "md5" / md5_dir[:2] / md5_dir[2:]
    return json.loads(p.read_text())        # [{"md5": ..., "relpath": ...}, ...]


def gs_exists(uri):
    return subprocess.run(["gcloud", "storage", "ls", uri], capture_output=True).returncode == 0


def main():
    remote = remote_url()
    bucket = remote.split("/")[2]
    out = {}
    for name in ("raw", "chips"):
        md5_dir = dir_hash(name)
        version = md5_dir.removesuffix(".dir")
        dest = f"gs://{bucket}/datasets/{name}/{version}"
        done = f"{dest}/_MANIFEST.json"
        if gs_exists(done):
            print(f"{name}: already staged at {dest}")
        else:
            entries = manifest(md5_dir)
            for e in entries:
                src = f"{remote}/files/md5/{e['md5'][:2]}/{e['md5'][2:]}"
                subprocess.run(["gcloud", "storage", "cp", "--quiet", src, f"{dest}/{e['relpath']}"], check=True)
                print(f"{name}: {e['relpath']}")
            tmp = ROOT / ".dvc" / "tmp" / f"{name}_manifest.json"
            tmp.write_text(json.dumps({"dvc_md5": md5_dir, "files": entries}, indent=2))
            subprocess.run(["gcloud", "storage", "cp", "--quiet", str(tmp), done], check=True)
            print(f"{name}: staged {len(entries)} files at {dest}")
        out[name] = {"gs": dest, "fuse": f"/gcs/{bucket}/datasets/{name}/{version}", "dvc_md5": md5_dir}
    (ROOT / "cloud" / "datasets.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
