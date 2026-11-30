# Crop-mapping image: data prep, baselines, U-Net training/scoring, ensemble, Earth Engine export.
# Used for Vertex AI custom jobs (GPU) and published to Docker Hub (CPU and GPU tags).
#   docker build -t unet-train:cpu --build-arg BASE_IMAGE=tensorflow/tensorflow:2.15.0 .
ARG BASE_IMAGE=tensorflow/tensorflow:2.15.0-gpu
FROM ${BASE_IMAGE}

ARG VERSION=dev
LABEL org.opencontainers.image.title="crop-mapping" \
      org.opencontainers.image.description="Corn/soybean/other segmentation from Sentinel-2: data prep, random forest baselines, U-Net / Attention U-Net (TF 2.15)" \
      org.opencontainers.image.source="https://github.com/zilongzhong/crop_mapping_gcp" \
      org.opencontainers.image.version="${VERSION}"

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=1
WORKDIR /app
COPY requirements-train.txt .
RUN pip install --no-cache-dir -r requirements-train.txt

COPY pyproject.toml .
COPY config/ config/
COPY etl/ etl/
COPY evaluation/ evaluation/
COPY models/ models/
COPY tests/__init__.py tests/__init__.py
COPY tests/unit/ tests/unit/
COPY docker/cropmap /usr/local/bin/cropmap

ENTRYPOINT ["cropmap"]
CMD ["help"]
