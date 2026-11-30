# crop_mapping_gcp

This is a repo about running crop detection models on GEE map through Cortex.

A U-Net maps corn, soybean and other land at 10 m from three-period 2024 Sentinel-2 composites (21 bands)
over five Corn Belt sites, with labels from the USDA Cropland Data Layer. It is trained on Iowa, Illinois
and Minnesota, versions are chosen on Nebraska, and it is tested on Indiana, which it never sees in
training. Training runs on Vertex AI, the model is served from a Vertex AI endpoint, and Google Earth
Engine displays the maps. Details and limitations: [MODEL_CARD.md](MODEL_CARD.md).

## Workflow

```mermaid
%%{init: {"themeVariables": {"fontSize": "18px"}}}%%
flowchart TD
  A["1. Data checks<br/>pytest on raw rasters"] --> B["2. Chips<br/>128 px, region split"]
  B --> C["3. Baselines<br/>majority, random forest"]
  B --> D["4. Train on Vertex AI<br/>U-Net, Spot T4"]
  C --> E["5. Gate<br/>U-Nets must beat baselines"]
  D --> E
  E --> F["6. Register and deploy<br/>Model Registry, endpoint"]
  F --> G["7. Earth Engine app<br/>and parity check"]
```

All steps run from the repository root; `make help` lists every target.

**Set up (once)**
```bash
conda create -n cropmap python=3.11 && conda activate cropmap
pip install -r requirements.txt
gcloud auth login && gcloud auth application-default login
dvc pull                                   # raw rasters and chips from GCS
```

**Steps 1, 2, 3 and 5: data checks, chips, baselines, gate (local)**
```bash
make repro                                 # dvc repro: raw checks -> chips -> chip checks -> baselines -> gate
make test                                  # unit tests + gate (also run by GitHub Actions on every push)
```

**Step 4: train on Vertex AI**
```bash
make docker-push                           # build the GPU training image (Cloud Build -> Artifact Registry)
make stage-data                            # DVC data -> versioned GCS folders the job reads
make vertex-train GPU=T4                   # Spot T4 job: U-Net + Attention U-Net
make vertex-status                         # repeat until JOB_STATE_SUCCEEDED
make fetch ensemble figures                # metrics, maps and models; soft-voting ensemble; figure
make repro                                 # step 5 again with the new metrics
```

**Step 6: register and deploy**
```bash
make push-model upload-model               # Earth Engine-compatible SavedModel -> GCS -> Model Registry
make promote V=v0-2-0                      # point alias "prod" at this version
make deploy                                # endpoint, about 15 minutes; billed while deployed
make predict-test                          # Earth Engine-format requests to the endpoint
make undeploy                              # remove the model from the endpoint when done
```

**Step 7: Earth Engine app and parity**
```bash
make ee-assets                             # once: the five input rasters as Earth Engine assets
make maps                                  # precomputed U-Net maps as assets (the app's static mode)
# publish ee/predict_on_map.js from the Code Editor as an app, then share the cropmap
# assets with the app's service account (<app-name>-<id>@<project>.iam.gserviceaccount.com) as Reader
make parity EE=data/ee/unet_ee_in_lafayette_v0-2-0.tif   # after a live-mode export from the script
```

**New version or rollback**
```bash
# edit config/unet.yaml: change one setting and bump `version` (e.g. 0.3.0)
make docker-push vertex-train MODELS=unet  # then wait: make vertex-status
make fetch repro
dvc metrics diff v0.2.0                    # compare with the current release; choose on Nebraska
make push-model upload-model && make promote V=v0-3-0 && make deploy
make promote V=v0-2-0 && make deploy       # roll back
```

**Refresh results**
```bash
make results gallery                       # tables below and in MODEL_CARD.md; Earth Engine figure
```

## Results

<!-- results:start -->
| Model | Version | Nebraska mIoU (val) | Indiana OA | Indiana macro F1 | Indiana mIoU |
|---|---|---|---|---|---|
| Majority class | - | 0.0992 | 0.7285 | 0.2810 | 0.2428 |
| Random forest | - | **0.9792** | 0.9898 | 0.9820 | 0.9649 |
| U-Net (class_weight none) | 0.1.0 | 0.9770 | 0.9949 | 0.9903 | 0.9809 |
| U-Net (class_weight balanced) | 0.2.0 | 0.9782 | **0.9953** | **0.9913** | **0.9828** |
| Attention U-Net | 0.1.0 run | 0.9765 | 0.9946 | 0.9899 | 0.9801 |
| Ensemble (mean prob.) | 0.1.0 run | 0.9784 | 0.9951 | 0.9907 | 0.9816 |

Earth Engine parity (unet_ee_in_lafayette_v0-1-0.tif): 99.96% class agreement with the local map, mean IoU -0.0002 vs offline (passed).
<!-- results:end -->

![Earth Engine app layers for the five sites](reports/figures/ee_static_demo_v0-2-0.png)

![Indiana: label, random forest, U-Net, Attention U-Net and ensemble](reports/figures/in_lafayette_predictions.png)

- All U-Net models beat the majority class and the random forest on Indiana; the U-Net halves the random
  forest's errors there, mostly on corn. On Nebraska the random forest stays slightly ahead.
- Version 0.2.0 (class-weighted loss) is in production. It beat 0.1.0 on Nebraska by 0.0012 mean IoU,
  with one training run per version.
- The Earth Engine map served through the endpoint matches the local pipeline.

## Links

- **Earth Engine app:** https://project-8782434a-5e8c-41a0-b18.projects.earthengine.app/view/cornsoybeanmapping
  shows the U-Net 0.2.0 maps for the five sites; add `#mode=live` to run the deployed model instead.
- **Docker Hub:** https://hub.docker.com/r/georgechung/crop-mapping has CPU and GPU images with everything
  needed to rerun chips, baselines and training; `docker run --rm georgechung/crop-mapping` lists the commands.
