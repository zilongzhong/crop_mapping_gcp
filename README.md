# crop_mapping_gcp
This is a repo about running crop detection models on GEE map through Cortex

## Setup

```bash
conda create -n cropmap python=3.11      # TF 2.15 (training/serving) needs Python 3.11
conda activate cropmap
pip install -r requirements.txt           # includes dvc[gs]; use this dvc, not the snap one
gcloud auth application-default login     # credentials for gs://xesa-cropmap (us-central1)
dvc pull                                  # raw rasters + chips from GCS
```

## Data / ETL pipeline

Raw inputs (`data/raw`, DVC-tracked): one 23-band GeoTIFF per region (EPSG:5070, 10 m):
21 features (`b2 b3 b4 b8 b11 b12 ndvi` × periods `p1 p2 p3`), `label` (0 other, 1 corn,
2 soybean, 255 ignore) and `cdl` (label source, never used as a feature).

`dvc repro` runs the stages in `dvc.yaml`. Settings live in `config/unet.yaml`.

| Stage | What it does |
|---|---|
| `check_raw` | `pytest tests/data/test_raw.py`: band names/order, dtype, CRS, resolution, AOI coverage, label values, no-data fraction, value ranges, NDVI consistent with B4/B8, split leakage |
| `make_chips` | `python -m etl.chips`: no-data pixels → ignore; 128×128 chips, stride 64; drop chips > 50% ignore; per-band mean/std from **train only** |
| `check_chips` | `pytest tests/data/test_chips.py`: shapes/dtypes, ignore limit, no labelled no-data, region-only splits, chips equal raster windows, stats sanity |

Split by region: train `ia_ames il_champaign mn_mankato`, val `ne_mead`, test `in_lafayette`.

Output `data/chips/<split>/x.npy` int16 `(N, 128, 128, 21)` channels-last, `y.npy` uint8
`(N, 128, 128)`, `meta.csv` (region, row, col); plus `stats.json` and `summary.json`.

## Baselines and the model gate

`baselines` stage (`python -m models.baselines`): a majority-class model (most frequent
train class) and a random forest on 50k pixels sampled per train region. Every model is
scored by `evaluation/metrics.py` on the same pixels: all non-ignore pixels of the region
raster, each counted once. Scores: overall accuracy, per-class F1 and IoU, macro F1, mean IoU,
in `reports/metrics/<model>.json` (`dvc metrics show`).

`check_models` stage (`pytest tests/models`): all models must have identical pixel supports,
and `unet` / `attention_unet` must beat both baselines on Indiana (test) in overall
accuracy, macro F1 and mean IoU (`eval.must_beat` in the config).

## Training U-Net / Attention U-Net on Vertex AI (GPU)

Training runs as a Vertex AI custom job on a Spot GPU in us-central1, from a TF 2.15 /
Python 3.11 image (`Dockerfile`, deps in `requirements-train.txt`; TensorFlow is kept out
of the local env because it pins protobuf 4, which breaks `dvc[gs]`).

```bash
python cloud/stage_data.py                    # DVC data -> gs://xesa-cropmap/datasets/{raw,chips}/<md5>/ (server-side copy)
gcloud builds submit --region=us-central1 --config=cloud/cloudbuild.yaml \
    --substitutions=_TAG=$(date -u +%Y%m%d-%H%M%S) .      # builds as SA cropmap-builder
python cloud/submit_train.py --image-tag <TAG> --gpu T4   # or --gpu V100
python cloud/fetch_run.py <RUN_ID> --with-model   # metrics -> reports/metrics/, maps + models -> artifacts/runs/
# Ensemble (soft voting: mean of U-Net + Attention U-Net probabilities), CPU inference in the same image:
docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD/data/raw:/data/raw:ro \
    -v $PWD/artifacts/runs/<RUN_ID>:/run --entrypoint python unet-train:cpu \
    -m models.ensemble --models-dir /run --raw-dir /data/raw --run-id <RUN_ID>
gcloud storage cp -r artifacts/runs/<RUN_ID>/ensemble gs://xesa-cropmap/runs/<RUN_ID>/
python cloud/fetch_run.py <RUN_ID>            # now also fetches reports/metrics/ensemble.json
dvc repro check_models                        # gate: U-Net, Attention U-Net and ensemble must beat both baselines on Indiana
python -m evaluation.figures --run-id <RUN_ID>   # reports/figures/in_lafayette_predictions.png
```

Local CPU smoke test of the same image:
`docker build -t unet-train:cpu --build-arg BASE_IMAGE=tensorflow/tensorflow:2.15.0 .` then run it
with `--chips-dir/--raw-dir` mounted, `--epochs 1 --max-steps 2`.

## Tests / CI

```bash
pytest tests/unit          # ETL logic on synthetic rasters, no data needed
pytest tests/data          # checks on real data (skips if not pulled; REQUIRE_DATA=1 to fail instead)
```

GitHub Actions (`.github/workflows/ci.yml`) runs unit tests on every push/PR. If the
`GCP_SA_KEY` secret is set, it also runs `dvc pull`, verifies `dvc.lock` is up to date,
and runs the data checks.

## Step-by-step with make (`make help`)

```bash
# Step 5: same image locally and on Vertex AI
make docker-build docker-smoke        # CPU variant of the training image + 1-epoch smoke test
make docker-push                      # GPU image via Cloud Build -> Artifact Registry (cloud/last_image_tag)
make stage-data vertex-train GPU=T4   # Spot GPU job; reads /gcs/xesa-cropmap/datasets/{raw,chips}/<md5>
make vertex-status
make fetch ensemble figures           # results of cloud/last_run (or RUN=...)

# Step 6: register, deploy, test
make push-model                       # EE-compatible SavedModel -> gs://xesa-cropmap/models/unet/0.1.0/ (immutable)
make serve-local request-local        # TF Serving 2.15.1 in Docker; EE-format requests, exactness + EE-tiled score
make upload-model && make promote V=v0-1-0
make deploy                           # endpoint cropmap-unet, n1-standard-4 x1: node-hour billing starts
make predict-test endpoint            # EE-format requests to the endpoint; prints the ee.Model.fromVertexAi snippet
make undeploy                         # stop billing when done
```

### Serving contract (Earth Engine `SERIALIZED_TF_TENSORS`)

`models/export.py` wraps the trained U-Net (pattern from Google's EE + Vertex AI FCNN example):
- input: one string per band, keyed by the 21 band names (`b2_p1` ... `ndvi_p3`); each is web-safe
  base64 of a serialized float32 `[H, W]` tensor in the export's scale (reflectance and NDVI x 1e4);
- any tile size: H, W are padded to a multiple of 16 and cropped back;
- output `probs`: per tile, base64 of a serialized float32 `[H, W, 3]` tensor (other, corn, soybean).

Earth Engine caps requests at 1.5 MB by default. A 96x96 tile is 1.03 MB, so use
`inputTileSize: [64, 64]`, `inputOverlapSize: [16, 16]`; EE-style tiling with these settings scores
Indiana the same as offline evaluation (mIoU 0.9810 vs 0.9809). Serving image:
`us-docker.pkg.dev/vertex-ai/prediction/tf2-cpu.2-15:latest` (past end of patch 2026-07-14,
available until 2027-01-14).
