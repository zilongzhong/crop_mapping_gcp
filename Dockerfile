# Training + scoring image for Vertex AI custom jobs (GPU) and local smoke tests (CPU):
#   docker build -t unet-train:cpu --build-arg BASE_IMAGE=tensorflow/tensorflow:2.15.0 .
ARG BASE_IMAGE=tensorflow/tensorflow:2.15.0-gpu
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=1
WORKDIR /app
COPY requirements-train.txt .
RUN pip install --no-cache-dir -r requirements-train.txt

COPY config/ config/
COPY etl/ etl/
COPY evaluation/ evaluation/
COPY models/ models/

ENTRYPOINT ["python", "-m", "models.train"]
