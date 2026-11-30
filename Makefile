# crop_mapping_gcp workflow. `make help` lists targets.
# Local tools run in the conda env `cropmap`; anything needing TensorFlow runs in the training image.

PY        ?= $(HOME)/miniconda3/envs/cropmap/bin/python
REGION    := us-central1
BUCKET    := xesa-cropmap
CPU_IMAGE := unet-train:cpu
TAG       ?= $(shell date -u +%Y%m%d-%H%M%S)
GPU       ?= T4
MODELS    ?= unet attention_unet
RUN       ?= $(shell cat cloud/last_run 2>/dev/null)
MODEL     ?= unet
VERSION   ?= $(shell $(PY) -c "import yaml; print(yaml.safe_load(open('config/unet.yaml'))['version'])")
V         ?= v$(subst .,-,$(VERSION))
EXPORT    := artifacts/export/$(MODEL)/$(VERSION)

DOCKER_TF := docker run --rm -u $$(id -u):$$(id -g) -e HOME=/tmp -v $(CURDIR):/work -w /work --entrypoint python
TF_QUIET  := 2>&1 | grep -vE "^20[0-9]{2}-.*(I|W) tensorflow|AVX|TensorRT|oneDNN|cpu_feature|WARNING:absl"

.PHONY: help data repro test ee-assets parity results docker-build docker-smoke docker-push stage-data vertex-train vertex-status fetch \
        ensemble figures push-model serve-local request-local stop-local upload-model promote deploy \
        predict-test endpoint undeploy serving-status

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-15s %s\n", $$1, $$2}'

# ---- data + tests (local) ----
data repro:      ## dvc repro: checks -> chips -> baselines -> model gate
	PATH=$(dir $(PY)):$$PATH dvc repro
test:            ## unit tests + model gate (no data needed)
	$(PY) -m pytest tests/unit tests/models -q

# ---- Step 5: same image locally and on Vertex AI ----
docker-build:    ## build the CPU variant of the training image
	docker build -t $(CPU_IMAGE) --build-arg BASE_IMAGE=tensorflow/tensorflow:2.15.0 .
docker-smoke:    ## 1 epoch x 2 steps + full-raster scoring, both models, in the CPU image
	rm -rf artifacts/smoke && mkdir -p artifacts/smoke
	docker run --rm -u $$(id -u):$$(id -g) -e HOME=/tmp -v $(CURDIR)/data:/data:ro \
	  -v $(CURDIR)/artifacts/smoke:/out $(CPU_IMAGE) train --chips-dir /data/chips --raw-dir /data/raw \
	  --out-dir /out --run-id smoke --epochs 1 --max-steps 2 $(TF_QUIET) | tail -6
docker-push:     ## build the GPU image on Cloud Build (as cropmap-builder) and push to Artifact Registry
	gcloud builds submit --region=$(REGION) --config=cloud/cloudbuild.yaml --substitutions=_TAG=$(TAG) .
	echo $(TAG) > cloud/last_image_tag
stage-data:      ## DVC data -> gs://$(BUCKET)/datasets/{raw,chips}/<md5>/ (server-side copy)
	$(PY) cloud/stage_data.py
vertex-train:    ## Spot GPU training job (GPU=T4|V100), image from cloud/last_image_tag
	$(PY) cloud/submit_train.py --image-tag $$(cat cloud/last_image_tag) --gpu $(GPU) --models $(MODELS) | tee cloud/last_job.json
	$(PY) -c "import json; print(json.load(open('cloud/last_job.json'))['run_id'])" > cloud/last_run
vertex-status:   ## recent training jobs
	gcloud ai custom-jobs list --region=$(REGION) --filter=labels.project=cropmap --sort-by=~createTime \
	  --limit=5 --format="table(displayName,state,createTime,endTime)"
fetch:           ## metrics, maps and models of RUN -> reports/metrics, artifacts/runs/RUN
	$(PY) cloud/fetch_run.py $(RUN) --with-model
ensemble:        ## soft-voting ensemble of RUN's models (CPU), published into the run folder
	$(DOCKER_TF) $(CPU_IMAGE) -m models.ensemble --models-dir artifacts/runs/$(RUN) --run-id $(RUN) $(TF_QUIET)
	gcloud storage cp --quiet -r artifacts/runs/$(RUN)/ensemble gs://$(BUCKET)/runs/$(RUN)/
	$(PY) cloud/fetch_run.py $(RUN)
figures:         ## reports/figures/in_lafayette_predictions.png
	$(PY) -m evaluation.figures --run-id $(RUN)

# ---- Step 6: register, deploy, test ----
push-model:      ## EE-compatible SavedModel of RUN's MODEL -> gs://$(BUCKET)/models/MODEL/VERSION/ (immutable)
	@if gcloud storage ls gs://$(BUCKET)/models/$(MODEL)/$(VERSION)/saved_model.pb >/dev/null 2>&1; then \
	  echo "gs://$(BUCKET)/models/$(MODEL)/$(VERSION) exists; versions are immutable, bump VERSION"; exit 1; fi
	test -d $(EXPORT) || $(DOCKER_TF) $(CPU_IMAGE) -m models.export \
	  --model artifacts/runs/$(RUN)/$(MODEL)/best.keras --out $(EXPORT) $(TF_QUIET)
	gcloud storage rsync -r $(EXPORT) gs://$(BUCKET)/models/$(MODEL)/$(VERSION)
	gcloud storage cp --quiet $(EXPORT).json gs://$(BUCKET)/models/$(MODEL)/$(VERSION)/model_card.json
	gcloud storage ls gs://$(BUCKET)/models/$(MODEL)/$(VERSION)/
	$(PY) -c "import json; p='cloud/versions.json'; v=json.load(open(p)); v['$(V)']={'version':'$(VERSION)','model':'$(MODEL)','run':'$(RUN)','artifact':'gs://$(BUCKET)/models/$(MODEL)/$(VERSION)'}; json.dump(v, open(p,'w'), indent=2)"
serve-local:     ## TF Serving 2.15.1 in Docker on :8501 with the exported model
	docker rm -f cropmap-serve >/dev/null 2>&1 || true
	docker run -d --name cropmap-serve -p 8501:8501 -v $(CURDIR)/$(EXPORT):/models/$(MODEL)/1:ro \
	  -e MODEL_NAME=$(MODEL) tensorflow/serving:2.15.1
	@for i in $$(seq 1 60); do curl -s localhost:8501/v1/models/$(MODEL) | grep -q AVAILABLE && break; sleep 1; done
	curl -s localhost:8501/v1/models/$(MODEL)
request-local:   ## EE-format requests to local serving: exactness check + EE-tiled Indiana score
	$(DOCKER_TF) --network host $(CPU_IMAGE) -m cloud.ee_client check \
	  --url http://localhost:8501/v1/models/$(MODEL):predict --keras artifacts/runs/$(RUN)/$(MODEL)/best.keras $(TF_QUIET)
	$(DOCKER_TF) --network host $(CPU_IMAGE) -m cloud.ee_client score --reference $(MODEL) \
	  --url http://localhost:8501/v1/models/$(MODEL):predict --out artifacts/serving/local.json $(TF_QUIET)
stop-local:      ## stop local TF Serving
	docker rm -f cropmap-serve
upload-model:    ## register gs://$(BUCKET)/models/MODEL/VERSION in Vertex Model Registry (alias V)
	$(PY) cloud/serving.py upload --model $(MODEL) --version $(VERSION) --alias $(V)
promote:         ## move alias "prod" to version V (e.g. make promote V=v0-1-0)
	$(PY) cloud/serving.py promote --model $(MODEL) --alias $(V)
deploy:          ## deploy the "prod" version to the endpoint (10-20 min; node billing starts)
	$(PY) cloud/serving.py deploy --model $(MODEL)
predict-test:    ## EE-format requests to the Vertex endpoint: exactness check + sampled EE-tiled score
	URL=$$($(PY) -c "import json; print('https://$(REGION)-aiplatform.googleapis.com/v1/' + json.load(open('cloud/serving.json'))['endpoint'] + ':predict')"); \
	TOKEN=$$(gcloud auth print-access-token); \
	$(DOCKER_TF) -e ACCESS_TOKEN=$$TOKEN $(CPU_IMAGE) -m cloud.ee_client check --url $$URL \
	  --keras artifacts/runs/$(RUN)/$(MODEL)/best.keras $(TF_QUIET) && \
	$(DOCKER_TF) -e ACCESS_TOKEN=$$TOKEN $(CPU_IMAGE) -m cloud.ee_client score --url $$URL \
	  --max-tiles 40 --out artifacts/serving/vertex_sample.json $(TF_QUIET)
endpoint:        ## endpoint path + ee.Model.fromVertexAi snippet
	$(PY) cloud/serving.py endpoint --model $(MODEL)
undeploy:        ## undeploy everything from the endpoint (stops billing)
	$(PY) cloud/serving.py undeploy --model $(MODEL)
serving-status:  ## registry versions + deployments
	$(PY) cloud/serving.py status

# ---- Step 7: Earth Engine ----
ee-assets:       ## ingest the 5 region rasters as EE assets (projects/<project>/assets/cropmap/...)
	$(PY) ee/upload_assets.py --wait
parity:          ## EE export vs local pipeline, e.g. make parity EE=data/ee/unet_ee_in_lafayette_v0-1-0.tif
	$(PY) -m evaluation.parity --ee $(EE)
results:         ## results tables from saved metrics -> README.md and MODEL_CARD.md blocks
	$(PY) -m evaluation.report --compact README.md --full MODEL_CARD.md

# ---- Docker Hub image (code + config + unit tests; data and outputs are mounted) ----
HUB       ?= georgechung/crop-mapping
hub-build:       ## build the Docker Hub image, CPU variant (tags VERSION-cpu, cpu, latest)
	docker build -t $(HUB):$(VERSION)-cpu -t $(HUB):cpu -t $(HUB):latest -t $(CPU_IMAGE) \
	  --build-arg BASE_IMAGE=tensorflow/tensorflow:2.15.0 --build-arg VERSION=$(VERSION) .
	docker run --rm -u $$(id -u):$$(id -g) -e HOME=/tmp $(HUB):$(VERSION)-cpu test
hub-build-gpu:   ## build the GPU variant (tags VERSION-gpu, gpu)
	docker build -t $(HUB):$(VERSION)-gpu -t $(HUB):gpu --build-arg VERSION=$(VERSION) .
hub-push:        ## push the CPU tags (needs `docker login`); hub-push-gpu for the GPU tags
	for t in $(VERSION)-cpu cpu latest; do docker push $(HUB):$$t; done
hub-push-gpu:
	for t in $(VERSION)-gpu gpu; do docker push $(HUB):$$t; done

# ---- static Earth Engine demo: precomputed maps of RUN's MODEL as EE assets ----
maps:            ## prediction maps for all regions -> GCS -> EE assets pred_MODEL_V_<region> (static app mode)
	$(DOCKER_TF) $(CPU_IMAGE) -m models.predict_regions --model artifacts/runs/$(RUN)/$(MODEL)/best.keras \
	  --out artifacts/maps/$(MODEL)/$(VERSION) $(TF_QUIET)
	gcloud storage cp --quiet artifacts/maps/$(MODEL)/$(VERSION)/pred_*.tif gs://$(BUCKET)/predictions/$(MODEL)/$(VERSION)/
	$(PY) ee/upload_assets.py --maps gs://$(BUCKET)/predictions/$(MODEL)/$(VERSION) --model $(MODEL) --alias $(V) --wait
gallery:         ## Earth Engine renders of the app layers for all regions -> reports/figures/ee_static_demo_V.png
	$(PY) ee/render_gallery.py --alias $(V)
