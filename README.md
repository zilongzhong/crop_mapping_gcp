# crop_mapping_gcp

This is a repo about running crop detection models on GEE map through Cortex.

A U-Net maps corn, soybean and other land at 10 m from three-period 2024 Sentinel-2 composites (21 bands)
over five Corn Belt sites, with labels from the USDA Cropland Data Layer. It is trained on Iowa, Illinois
and Minnesota, versions are chosen on Nebraska, and it is tested on Indiana, which it never sees in
training. Training runs on Vertex AI, the model is served from a Vertex AI endpoint, and Google Earth
Engine displays the maps. Details and limitations: [MODEL_CARD.md](MODEL_CARD.md).

## Results

<!-- results:start -->
| Model | Version | Nebraska mIoU (val) | Indiana OA | Indiana macro F1 | Indiana mIoU |
|---|---|---|---|---|---|
| Majority class | - | 0.0992 | 0.7285 | 0.2810 | 0.2428 |
| Random forest | - | 0.9792 | 0.9898 | 0.9820 | 0.9649 |
| U-Net (class_weight none) | 0.1.0 | 0.9770 | 0.9949 | 0.9903 | 0.9809 |
| U-Net (class_weight balanced) | 0.2.0 | 0.9782 | 0.9953 | 0.9913 | 0.9828 |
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

1. **Set up:** `conda create -n cropmap python=3.11`, `pip install -r requirements.txt`,
   `gcloud auth application-default login`, `dvc pull`.
2. **Check data, make chips, run baselines:** `make repro` (raw-data checks, 128 px chips, chip checks,
   majority class and random forest, model gate).
3. **Train on Vertex AI:** `make docker-push stage-data vertex-train GPU=T4`, then `make fetch ensemble figures`.
4. **Test:** `make test`. U-Net, Attention U-Net and the ensemble must beat both baselines on Indiana;
   GitHub Actions runs this on every push.
5. **Register and deploy:** `make push-model upload-model`, `make promote V=v0-2-0`, `make deploy`,
   then `make predict-test`.
6. **Earth Engine:** `make ee-assets maps`, publish `ee/predict_on_map.js` as an app, check it with
   `make parity EE=data/ee/<export>.tif`.
7. **New version or rollback:** change a setting and `version` in `config/unet.yaml`, retrain, choose on
   Nebraska. Roll back with `make promote V=v0-1-0 && make deploy`.
8. **Refresh results:** `make results gallery`. `make help` lists every target.

## Cost and cleanup

- Training runs on a Spot T4 GPU, about 7 minutes per model.
- The endpoint is billed per node-hour only while a model is deployed: `make deploy` before a live demo,
  `make undeploy` after. The static Earth Engine app costs nothing.

## Links

- **Earth Engine app:** https://project-8782434a-5e8c-41a0-b18.projects.earthengine.app/view/cornsoybeanmapping
  shows the U-Net 0.2.0 maps for the five sites; add `#mode=live` to run the deployed model instead.
- **Docker Hub:** https://hub.docker.com/r/georgechung/crop-mapping has CPU and GPU images with everything
  needed to rerun chips, baselines and training; `docker run --rm georgechung/crop-mapping` lists the commands.
