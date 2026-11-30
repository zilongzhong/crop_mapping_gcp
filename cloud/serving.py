"""Vertex AI Model Registry + endpoint for the Earth Engine-compatible model.

  upload   --version 0.1.0 --alias v0-1-0   register gs://<bucket>/models/<model>/<version>/ as a new
                                            version of model "cropmap-<model>" (TF 2.15 CPU container)
  promote  --alias v0-1-0                   move alias "prod" to that version
  deploy                                    create endpoint "cropmap-<model>" if needed, deploy the "prod"
                                            version (100% traffic), then undeploy older versions
  endpoint                                  endpoint path + ee.Model.fromVertexAi snippet
  undeploy                                  remove all deployed models (stops node-hour billing)
  status                                    registry versions and what is deployed

State (resource IDs, not secrets) is kept in cloud/serving.json. REST calls use
`gcloud auth print-access-token`.
"""
import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "cloud" / "serving.json"
REGION = "us-central1"
API = f"https://{REGION}-aiplatform.googleapis.com/v1"
CONTAINER = "us-docker.pkg.dev/vertex-ai/prediction/tf2-cpu.2-15:latest"
PROD = "prod"


def sh(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def rest(method, path, body=None):
    url = path if path.startswith("http") else f"{API}/{path}"
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {sh('gcloud', 'auth', 'print-access-token')}",
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        sys.exit(f"{method} {url} -> HTTP {e.code}: {e.read().decode()[:800]}")


def wait(op, label, every=30):
    t0 = time.time()
    while not op.get("done"):
        time.sleep(every)
        op = rest("GET", op["name"])
        print(f"  {label}: {int(time.time() - t0)}s", flush=True)
    if "error" in op:
        sys.exit(f"{label} failed: {op['error']}")
    return op.get("response", {})


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(s):
    STATE.write_text(json.dumps(s, indent=2) + "\n")


def ctx(args):
    # Vertex AI accepts the project ID in resource paths, so no Resource Manager lookup
    # (that API is rate-limited per gcloud client and is not needed here).
    project = sh("gcloud", "config", "get-value", "project")
    bucket = json.loads((ROOT / "cloud" / "datasets.json").read_text())["chips"]["gs"].split("/")[2]
    return project, project, bucket


def versions(model_name):
    return rest("GET", f"{model_name}:listVersions").get("models", [])


def version_with_alias(model_name, alias):
    for v in versions(model_name):
        if alias in v.get("versionAliases", []):
            return v["versionId"]
    sys.exit(f"no version of {model_name} has alias {alias!r}")


def cmd_upload(args):
    project, number, bucket = ctx(args)
    state = load_state()
    uri = f"gs://{bucket}/models/{args.model}/{args.version}"
    if subprocess.run(["gcloud", "storage", "ls", f"{uri}/saved_model.pb"], capture_output=True).returncode:
        sys.exit(f"{uri}/saved_model.pb not found; run `make push-model` first")
    body = {"model": {"displayName": f"cropmap-{args.model}", "artifactUri": uri,
                      "containerSpec": {"imageUri": CONTAINER},
                      "versionAliases": [args.alias], "versionDescription": f"artifact {uri}"}}
    if state.get("model"):
        body["parentModel"] = state["model"]
    resp = wait(rest("POST", f"projects/{project}/locations/{REGION}/models:upload", body), "upload", every=10)
    state["model"] = resp["model"]
    save_state(state)
    print(f"registered {state['model']} version {resp.get('modelVersionId')} (alias {args.alias}) <- {uri}")


def cmd_promote(args):
    model = load_state()["model"]
    target = version_with_alias(model, args.alias)
    for v in versions(model):
        if PROD in v.get("versionAliases", []) and v["versionId"] != target:
            rest("POST", f"{model}@{v['versionId']}:mergeVersionAliases", {"versionAliases": [f"-{PROD}"]})
    rest("POST", f"{model}@{target}:mergeVersionAliases", {"versionAliases": [PROD]})
    print(f"{model}: alias {PROD!r} -> version {target} ({args.alias})")


def cmd_deploy(args):
    project, number, _ = ctx(args)
    state = load_state()
    model = state["model"]
    version = version_with_alias(model, PROD)
    if not state.get("endpoint"):
        out = subprocess.run(["gcloud", "ai", "endpoints", "create", f"--region={REGION}",
                              f"--display-name=cropmap-{args.model}"], capture_output=True, text=True)
        m = re.search(r"projects/[^/\s]+/locations/[^/\s]+/endpoints/(\d+)", out.stdout + out.stderr)
        if out.returncode or not m:
            sys.exit(out.stdout + out.stderr)
        state["endpoint"] = f"projects/{number}/locations/{REGION}/endpoints/{m.group(1)}"
        save_state(state)
        print(f"created endpoint {state['endpoint']}")
    old = [d["id"] for d in rest("GET", state["endpoint"]).get("deployedModels", [])]
    body = {"deployedModel": {"model": f"{model}@{version}", "displayName": f"cropmap-{args.model}-v{version}",
                              "dedicatedResources": {"machineSpec": {"machineType": args.machine_type},
                                                     "minReplicaCount": 1, "maxReplicaCount": args.max_replicas}},
            "trafficSplit": {"0": 100}}
    print(f"deploying {model}@{version} ({PROD}) on {args.machine_type} to {state['endpoint']} (10-20 min)")
    resp = wait(rest("POST", f"{state['endpoint']}:deployModel", body), "deploy")
    print(f"deployed model id {resp.get('deployedModel', {}).get('id')}")
    for d in old:
        wait(rest("POST", f"{state['endpoint']}:undeployModel", {"deployedModelId": d}), f"undeploy {d}")
    cmd_endpoint(args)


def cmd_undeploy(args):
    ep = load_state().get("endpoint")
    if not ep:
        sys.exit("no endpoint in cloud/serving.json")
    for d in rest("GET", ep).get("deployedModels", []):
        wait(rest("POST", f"{ep}:undeployModel", {"deployedModelId": d["id"]}), f"undeploy {d['id']}")
        print(f"undeployed {d['id']} ({d.get('displayName')}); node billing stopped")


def cmd_endpoint(args):
    ep = load_state()["endpoint"]
    deployed = rest("GET", ep).get("deployedModels", [])
    print(f"endpoint: {ep}")
    print(f"predict URL: {API}/{ep}:predict")
    print("deployed:", [(d["id"], d.get("model", "").split("/")[-1]) for d in deployed] or "nothing")
    print(f"""
// Full map + parity export: ee/predict_on_map.js (set ENDPOINT to the path above).
// Earth Engine (Code Editor). `image` must carry the 21 training bands, same names and
// scale as the export (S2 SR x 1e4, NDVI x 1e4), as float.
var model = ee.Model.fromVertexAi({{
  endpoint: '{ep}',
  inputTileSize: [64, 64],
  inputOverlapSize: [16, 16],      // 96x96 px sent: ~1.03 MB, under the 1.5 MB default
  proj: ee.Projection('EPSG:5070', [10, 0, 5, 0, -10, 5]),   // training rasters' 10 m grid (5 m offset)
  fixInputProj: true,
  outputBands: {{'probs': {{'type': ee.PixelType.float(), 'dimensions': 1}}}}
}});
var probs = model.predictImage(image.float());            // per pixel: [other, corn, soybean]
var classes = probs.arrayArgmax().arrayGet(0).rename('class');""")


def cmd_status(args):
    s = load_state()
    if s.get("model"):
        for v in versions(s["model"]):
            print(f"version {v['versionId']}: aliases {v.get('versionAliases')} artifact {v.get('artifactUri')}")
    if s.get("endpoint"):
        for d in rest("GET", s["endpoint"]).get("deployedModels", []):
            print(f"deployed {d['id']}: {d.get('model')} {d.get('dedicatedResources', {}).get('machineSpec')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["upload", "promote", "deploy", "endpoint", "undeploy", "status"])
    ap.add_argument("--model", default="unet")
    ap.add_argument("--version", default="0.1.0")
    ap.add_argument("--alias", default="v0-1-0")
    ap.add_argument("--machine-type", default="n1-standard-4")
    ap.add_argument("--max-replicas", type=int, default=1)
    args = ap.parse_args()
    {"upload": cmd_upload, "promote": cmd_promote, "deploy": cmd_deploy, "endpoint": cmd_endpoint,
     "undeploy": cmd_undeploy, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    main()
