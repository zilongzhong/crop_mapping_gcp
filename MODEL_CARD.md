# Model card: cropmap-unet

## Model details

| | |
|---|---|
| Name | `cropmap-unet` (Vertex AI Model Registry, us-central1, model `2874625322064543744`) |
| Production version | 0.2.0, alias `v0-2-0` / `prod` (registry version 2) |
| Previous version | 0.1.0, alias `v0-1-0` (registry version 1), kept for rollback |
| Task | Semantic segmentation of 10 m pixels into `other`, `corn`, `soybean` |
| Architecture | U-Net, 4 down-samplings, 32 base filters, batch norm, bottleneck spatial dropout 0.1; 7.77 M parameters |
| Framework | TensorFlow 2.15 / tf.keras, Python 3.11 |
| Training | Vertex AI custom job, Spot NVIDIA T4, image `unet-train` in Artifact Registry `cropmap` |
| Training runs | 0.2.0: `20261130-143848-t4`; 0.1.0: `20261130-032409-t4` |
| Artifacts | `gs://xesa-cropmap/models/unet/<version>/` (Earth Engine-compatible SavedModel, `model_card.json`) |
| Serving | Vertex AI prebuilt `tf2-cpu.2-15` container, endpoint `cropmap-unet`, called by `ee.Model.fromVertexAi` |
| Difference between versions | 0.2.0 uses inverse-frequency class weights in the loss (`class_weight: balanced`); everything else is identical |

## Intended use

- Mapping corn and soybean fields in the US Corn Belt for the 2024 season from Sentinel-2 composites built
  exactly like the training export, in Earth Engine or offline.
- Area statistics and maps at field to county scale, demos, and as a baseline for further modelling.

Out of scope: other years, regions outside the Corn Belt, other crops, inputs built with a different
compositing recipe, and decisions about individual farms (insurance, compliance, payments) without
independent ground validation.

## Training data

- Five 2024 sites, about 10 x 10 km each, EPSG:5070 at 10 m: train `ia_ames`, `il_champaign`, `mn_mankato`;
  validation `ne_mead`; test `in_lafayette`.
- Inputs: 21 bands, Sentinel-2 surface reflectance B2, B3, B4, B8, B11, B12 and NDVI for three periods
  (`p1`, `p2`, `p3`), scaled x1e4. Normalisation statistics come from the training regions only.
- Labels: derived from the USDA Cropland Data Layer 2024 (corn, soybean, everything else). Pixels on CDL
  class boundaries and no-data pixels are `ignore` and excluded from loss and scores.
- 719 training chips of 128 x 128 px (stride 64, at most 50% ignore), with random 90-degree rotations and flips.

## Evaluation

Metrics are overall accuracy, macro F1, mean IoU and per-class F1/IoU over every non-ignore pixel of the
region raster, each counted once, the same pixels for every model. Versions are chosen on Nebraska and
reported on Indiana. A gate (`tests/models`) requires each deployed model type to beat a majority-class
baseline and a pixel random forest on Indiana in all three headline metrics.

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

Serving checks: the endpoint's answers to Earth Engine-format requests match the model run directly
(max probability difference at most 1.3e-6, 100% class agreement), and the Earth Engine map matches the local
pipeline (parity table above).

## Limitations and risks

- **Labels are CDL, not ground truth.** Scores measure agreement with a classifier; CDL's own errors are
  inherited, and pixel models can agree with CDL very closely.
- **Field edges are not scored.** Ignore pixels sit on class boundaries, so the scores describe field
  interiors and overstate accuracy at edges.
- **Small and narrow evaluation.** One test region and one validation region, one year. The random forest
  is slightly better on Nebraska, so the U-Net's advantage is not uniform across regions.
- **Single training run per version.** The 0.1.0 to 0.2.0 improvement (+0.0012 mean IoU on Nebraska) is
  within plausible seed-to-seed variation.
- **Input recipe dependence.** The model expects the exact 21-band composite of the training export; a
  different date window, cloud mask or scale will shift its inputs without any error being raised.
- **Class balance shift.** Indiana is 73% "other" against 52% in training; class-weighted training (0.2.0)
  trades a little "other" accuracy for corn and soybean.
- **Serving runtime.** The TF 2.15 serving image is past end of patch (2026-07-14) and available only until
  2027-01-14.

## Ethical considerations

Crop maps can inform subsidies, insurance and land markets. Errors are not uniform: smaller or irregular
fields and field edges are more likely to be wrong. Use the map for aggregate statistics, check it against
local knowledge, and do not use it alone for decisions about individual landholders.
