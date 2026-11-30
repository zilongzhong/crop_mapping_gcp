# crop_mapping_gcp

This is a repo about running crop detection models on GEE map through Cortex.

Per-pixel corn / soybean / other classification from multi-date Sentinel-2 composites over five
Corn Belt sites (2024). A U-Net is trained on Vertex AI, served from a Vertex AI endpoint, and called
from Google Earth Engine with `ee.Model.fromVertexAi`. Every step is reproducible with `make` and
guarded by tests. See [MODEL_CARD.md](MODEL_CARD.md) for intended use and limitations.

## Demo and reproduction

| | Link |
|---|---|
| Earth Engine app (static maps; `#mode=live` while a model is deployed) | https://project-8782434a-5e8c-41a0-b18.projects.earthengine.app/view/cornsoybeanmapping |
| Docker image (CPU and GPU) | https://hub.docker.com/r/georgechung/crop-mapping |
| Source code | https://github.com/zilongzhong/crop_mapping_gcp |

![Earth Engine demo layers for all five regions](reports/figures/ee_static_demo_v0-2-0.png)

Reproduce the models with Docker (no Google Cloud account needed). Put the five exported region
rasters in `data/raw/` (`cornbelt_<region>_2024.tif`, 23 bands, see [Data](#data)); they are kept in a
private GCS bucket, so ask the authors for access or export them from Earth Engine.

```bash
docker pull georgechung/crop-mapping:0.2.0-cpu          # or :0.2.0-gpu with --gpus all
alias cropmap='docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD/data:/app/data \
  -v $PWD/reports:/app/reports -v $PWD/artifacts:/app/artifacts georgechung/crop-mapping:0.2.0-cpu'
cropmap test                                            # unit tests inside the image
cropmap chips                                           # 128 px chips, region split
cropmap baselines                                       # majority + random forest -> reports/metrics
cropmap train --models unet attention_unet --out-dir artifacts/runs/local
```
The random forest reproduces the reported metrics exactly (seeded); U-Net scores vary slightly with
hardware and seed. The full Google Cloud workflow (Vertex AI training, registry, endpoint, Earth Engine)
is under [Workflow](#workflow).

```mermaid
flowchart LR
  A[GEE export<br/>5 region GeoTIFFs] --> B[check_raw<br/>pytest]
  B --> C[make_chips<br/>128 px, stride 64]
  C --> D[check_chips<br/>pytest]
  B --> E[baselines<br/>majority, random forest]
  D --> F[Vertex AI training<br/>Spot GPU, TF 2.15]
  E --> G[check_models<br/>must beat baselines]
  F --> G
  F --> H[EE-compatible SavedModel<br/>Model Registry]
  H --> I[Vertex AI endpoint]
  I --> J[Earth Engine map<br/>+ parity check]
```

## Results

Scores are pixel agreement with CDL-derived labels. Split is by region, so the test region (Indiana)
is never seen in training; versions are chosen on Nebraska and reported on Indiana.
Regenerate with `make results`.

<!-- results:start -->
**Indiana (in_lafayette, test region, never seen in training)**: 919,179 scored pixels, ignore pixels excluded, same pixels for every model.

| Model | Version | OA | Macro F1 | Mean IoU | F1 other | F1 corn | F1 soybean | IoU other | IoU corn | IoU soybean |
|---|---|---|---|---|---|---|---|---|---|---|
| Majority class | - | 0.7285 | 0.2810 | 0.2428 | 0.8429 | 0.0000 | 0.0000 | 0.7285 | 0.0000 | 0.0000 |
| Random forest (pixels) | - | 0.9898 | 0.9820 | 0.9649 | 0.9947 | 0.9630 | 0.9881 | 0.9895 | 0.9287 | 0.9764 |
| U-Net (class_weight none) | 0.1.0 | 0.9949 | 0.9903 | 0.9809 | 0.9980 | 0.9840 | 0.9889 | 0.9961 | 0.9685 | 0.9781 |
| U-Net (class_weight balanced) | 0.2.0 | 0.9953 | 0.9913 | 0.9828 | 0.9980 | 0.9852 | 0.9907 | 0.9960 | 0.9709 | 0.9816 |
| Attention U-Net | 0.1.0 run | 0.9946 | 0.9899 | 0.9801 | 0.9977 | 0.9834 | 0.9886 | 0.9954 | 0.9673 | 0.9775 |
| Ensemble (mean prob.) | 0.1.0 run | 0.9951 | 0.9907 | 0.9816 | 0.9980 | 0.9845 | 0.9896 | 0.9961 | 0.9694 | 0.9794 |

**Nebraska (ne_mead, validation region, used to choose versions)**

| Model | Version | OA | Macro F1 | Mean IoU |
|---|---|---|---|---|
| Majority class | - | 0.2976 | 0.1529 | 0.0992 |
| Random forest (pixels) | - | 0.9897 | 0.9895 | 0.9792 |
| U-Net (class_weight none) | 0.1.0 | 0.9884 | 0.9884 | 0.9770 |
| U-Net (class_weight balanced) | 0.2.0 | 0.9890 | 0.9890 | 0.9782 |
| Attention U-Net | 0.1.0 run | 0.9884 | 0.9881 | 0.9765 |
| Ensemble (mean prob.) | 0.1.0 run | 0.9893 | 0.9891 | 0.9784 |

**Earth Engine parity** (`make parity`): EE map from the Vertex AI endpoint vs the local map of the same version

| EE export | Run | Coverage | Class agreement | EE mean IoU | Diff vs offline | Result |
|---|---|---|---|---|---|---|
| `unet_ee_in_lafayette_v0-1-0.tif` | 20261130-032409-t4 | 100.00% | 99.96% | 0.9807 | -0.0002 | passed |
<!-- results:end -->

![Indiana predictions](reports/figures/in_lafayette_predictions.png)

Main findings:
- Both U-Nets and their ensemble beat both baselines on Indiana; the U-Net roughly halves the random
  forest's errors there (most of the gain is corn). On Nebraska the random forest is slightly ahead.
- Attention gates add nothing measurable here. The soft-voting ensemble is marginally better than either
  member but doubles serving cost, so the plain U-Net is deployed.
- Version 0.2.0 (`class_weight: balanced`) beat 0.1.0 on Nebraska by +0.0012 mean IoU with one training
  run each, so part of the gap may be seed noise.
- The Earth Engine map produced through the deployed endpoint matches the local pipeline (parity table).

## Data

`data/raw` (DVC-tracked, GCS remote `gs://xesa-cropmap/dvc`): one 23-band GeoTIFF per region,
EPSG:5070 at 10 m. 21 features (`b2 b3 b4 b8 b11 b12 ndvi` x periods `p1 p2 p3`, export scale x1e4),
`label` (0 other, 1 corn, 2 soybean, 255 ignore) and `cdl` (label source, never a feature).

| Split | Regions |
|---|---|
| train | `ia_ames`, `il_champaign`, `mn_mankato` |
| val | `ne_mead` |
| test | `in_lafayette` |

Data issues found and handled by the pipeline:
- Reprojection left empty corners (1-16% of each scene) labelled 0 ("other"); they are remapped to ignore.
- Ignore pixels are CDL class boundaries, so scores exclude field edges.
- All rasters sit on a 10 m grid offset by 5 m from the default EPSG:5070 grid; the Earth Engine
  script uses that exact grid.

## Repository layout

| Path | Contents |
|---|---|
| `config/unet.yaml` | data contract, checks, chips, split, baselines, model/train/predict, ensemble, `version` |
| `etl/` | read rasters by band name, clean labels, cut chips |
| `models/` | baselines, U-Net / Attention U-Net, training, ensemble, Earth Engine export wrapper |
| `evaluation/` | shared metrics, full-raster inference, figures, parity, results tables |
| `cloud/` | data staging, Cloud Build, Vertex training jobs, run fetch, registry/endpoint, EE-format client |
| `ee/` | Earth Engine asset ingestion and the Code Editor script |
| `tests/` | `unit` (synthetic rasters), `data` (real data checks), `models` (beat-the-baselines gate) |
| `reports/` | metrics, figures, parity results, test reports (git-tracked) |

## Setup

```bash
conda create -n cropmap python=3.11      # TF 2.15 (training and serving image) needs Python 3.11
conda activate cropmap
pip install -r requirements.txt           # ETL, baselines, dvc[gs], earthengine-api (no TensorFlow)
gcloud auth login && gcloud auth application-default login
dvc pull                                  # raw rasters + chips from GCS
make help                                 # every step below
```

TensorFlow 2.15 lives only in the training image (`Dockerfile`, `requirements-train.txt`): it pins
protobuf 4, which breaks the Google Cloud libraries that `dvc[gs]` needs.

## Workflow

```bash
# Data, baselines, model gate (local)
make repro                 # dvc repro: check_raw -> make_chips -> check_chips, baselines, check_models
make test                  # unit tests + model gate

# Train on Vertex AI with the same image
make docker-build docker-smoke        # CPU image + 1-epoch smoke test of train + scoring
make docker-push                      # GPU image via Cloud Build (service account cropmap-builder)
make stage-data                       # DVC data -> gs://xesa-cropmap/datasets/{raw,chips}/<md5>/ (server-side)
make vertex-train GPU=T4 MODELS=unet  # Spot GPU custom job (T4 or V100); reads /gcs/xesa-cropmap/...
make vertex-status
make fetch ensemble figures           # metrics/maps/models of the run, soft-voting ensemble, figure

# Register, serve, deploy
make push-model                       # EE-compatible SavedModel -> gs://xesa-cropmap/models/unet/<version>/
make serve-local request-local        # TF Serving 2.15.1 + Earth Engine-format requests (exactness, EE-tiled score)
make upload-model && make promote V=v0-2-0
make deploy                           # endpoint cropmap-unet, 1 x n1-standard-4: billing starts
make predict-test endpoint            # requests to the endpoint; prints the ee.Model.fromVertexAi snippet
make undeploy                         # stop billing

# Earth Engine
make ee-assets                        # ingest the 5 rasters as EE assets
make parity EE=data/ee/unet_ee_in_lafayette_<alias>.tif
make results                          # refresh the README results block
```

## Serving contract (Earth Engine `SERIALIZED_TF_TENSORS`)

`models/export.py` wraps the trained U-Net, following Google's Earth Engine + Vertex AI example:
- Input: one string per band, keyed by the 21 band names (`b2_p1` ... `ndvi_p3`): web-safe base64 of a
  serialized float32 tensor, `[H, W]` or `[H, W, 1]`, in the export's scale (x1e4).
- Any tile size: H and W are padded to a multiple of 16 and cropped back.
- Output `probs`: per tile, base64 of a serialized float32 `[H, W, 3]` tensor (other, corn, soybean).

Earth Engine caps a request at 1.5 MB by default (`maxPayloadBytes`). One 128x128 tile of 21 float
bands is about 1.84 MB, so use `inputTileSize: [64, 64]` with `inputOverlapSize: [16, 16]`
(documented as overlap "along each edge": 96x96 px, about 1.03 MB). Earth Engine-style tiling with these
settings scores Indiana the same as the offline evaluation.

Serving image: `us-docker.pkg.dev/vertex-ai/prediction/tf2-cpu.2-15:latest`. Its patch and support
ended 2026-07-14 and it is available until 2027-01-14; plan the move to a newer TensorFlow before then.

## Earth Engine app

Demo: https://project-8782434a-5e8c-41a0-b18.projects.earthengine.app/view/cornsoybeanmapping

`ee/predict_on_map.js` is one script with two modes:

| Mode | U-Net layer comes from | Needs | Cost |
|---|---|---|---|
| `static` (default) | precomputed maps, assets `cropmap/pred_unet_<alias>_<region>` (`make maps`) | nothing | none |
| `live` (`#mode=live` in the app URL) | the Vertex AI endpoint, per tile (`ee.Model.fromVertexAi`), zoom 14+ | a deployed model (`make deploy`) | node-hours while deployed |

Add `#region=<name>` to open a region (`ia_ames`, `il_champaign`, `mn_mankato`, `ne_mead`,
`in_lafayette`); both can be combined, e.g. `#mode=live&region=ne_mead`. The static maps are the
offline predictions used for the reported metrics, and match the endpoint's output (parity).

```bash
make ee-assets                    # once: the 5 exported rasters as EE assets (inputs, labels)
make maps RUN=<run>               # static maps of the current VERSION for all regions -> EE assets
```
To publish: paste the script into the Code Editor (project selected), set `STATIC_ALIAS` /
`LIVE_ALIAS`, keep `EXPORT_TASK = false`, then Apps > publish. If the app shows the basemap but no
data layers, share the `cropmap` asset folder with the app (Assets tab > Share).

Parity check (Code Editor, model deployed): set `DEFAULT_MODE = 'live'` and `EXPORT_TASK = true`,
run, start the task, save the GeoTIFF from Drive (`cropmap_ee/`) into `data/ee/`, then
`make parity EE=data/ee/unet_ee_<region>_<alias>.tif`. Parity needs >= 99.9% coverage, >= 99.5% class
agreement with the local map of the same version, and mean IoU within 0.002.

The script runs on the ingested training rasters. Running anywhere else needs `buildComposite()` to
reproduce the original Sentinel-2 export recipe (dates, cloud masking, compositing, scale).

## Docker image

`georgechung/crop-mapping` on Docker Hub (tags `0.2.0-cpu`, `cpu`, `latest`; GPU: `0.2.0-gpu`, `gpu`): TF 2.15, Python 3.11,
scikit-learn and the code for data prep, baselines, U-Net training, ensemble, maps and export, plus
unit tests. Data and outputs are mounted; `config/unet.yaml` can be replaced to train variants.

```bash
docker run --rm georgechung/crop-mapping                     # help
docker run --rm georgechung/crop-mapping test                # unit tests inside the image
docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp \
  -v $PWD/data:/app/data -v $PWD/reports:/app/reports -v $PWD/artifacts:/app/artifacts \
  georgechung/crop-mapping baselines                         # majority + random forest
docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD/data:/app/data -v $PWD/artifacts:/app/artifacts \
  georgechung/crop-mapping train --models unet --out-dir artifacts/runs/local
```
Build and push: `make hub-build hub-push` (needs `docker login -u georgechung` with a Docker Hub
access token). Vertex AI training uses the same Dockerfile with the GPU base, from Artifact Registry.

## Versions and rollback

`version` and `train.class_weight` live in `config/unet.yaml`. `make push-model upload-model` registers
`gs://xesa-cropmap/models/unet/<version>/` as a new version of the `cropmap-unet` model (alias
`v<version>` with dashes); `cloud/versions.json` maps aliases to training runs. Git tags mark releases,
so `dvc metrics diff v0.1.0` compares with a release.

| Alias | class_weight | Training run | Status |
|---|---|---|---|
| `v0-1-0` | none | `20261130-032409-t4` | registered (version 1) |
| `v0-2-0` | balanced | `20261130-143848-t4` | `prod` (version 2) |

Promote and deploy: `make promote V=v0-2-0 && make deploy`. Roll back: `make promote V=v0-1-0 && make deploy`.

## Tests and CI

```bash
make test                 # tests/unit (synthetic rasters, metrics, ensemble, class weights, EE tiling) + tests/models
pytest tests/data         # real-data checks (skip unless data is pulled; REQUIRE_DATA=1 makes them fail)
```

GitHub Actions (`.github/workflows/ci.yml`) runs the unit tests and the model gate on every push and
pull request. With a `GCP_SA_KEY` secret it also pulls the data, checks `dvc.lock` is current and runs
the data checks.

## Cost and cleanup

- Training uses Spot GPUs (project quota: 1 T4, 1 V100 in us-central1); a run takes about 7 minutes
  per model plus any wait for capacity.
- The endpoint bills per node-hour while a model is deployed: `make undeploy` after demos, `make deploy`
  (about 15 minutes) before them. An empty endpoint and registry versions cost nothing to keep.
- Images build as `cropmap-builder`, which only has read on the Cloud Build source bucket, write on the
  `cropmap` Artifact Registry repo and log writing.
