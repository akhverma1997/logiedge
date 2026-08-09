# LogiEdge — Edge Inference Container (Component D, Task D2)
#
# Layer ordering is deliberate for the OTA layer-cache demo:
#   - the pip install layer is built BEFORE the model is copied, so it stays
#     cached across model updates;
#   - COPY model.tflite is the LAST heavy layer, so a model-only change
#     rebuilds ONLY that layer (a few hundred KB), not the ~150 MB deps layer.
#
# MODEL_PATH lets the same image run any variant without a rebuild.

FROM python:3.11-slim

WORKDIR /app

# 1. system deps (rarely change) -------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 2. python deps (change only when requirements change) --------------------
#    All pip install layers appear BEFORE the model COPY (spec requirement).
#    ca-bundle*.pem is optional: only needed on networks with an MITM proxy
#    intercepting TLS to PyPI (e.g. behind certain corporate firewalls). Not
#    committed to the repo; add your own ca-bundle.pem next to this Dockerfile
#    if `pip install` below fails with a certificate verification error.
COPY ca-bundle*.pem /tmp/ca-certs/
COPY requirements.txt .
RUN if [ -f /tmp/ca-certs/ca-bundle.pem ]; then \
        cp /tmp/ca-certs/ca-bundle.pem /usr/local/share/ca-certificates/corp-ca-bundle.crt && \
        export PIP_CERT=/usr/local/share/ca-certificates/corp-ca-bundle.crt; \
    fi; \
    rm -rf /tmp/ca-certs; \
    pip install --no-cache-dir -r requirements.txt

# 3. application code (changes occasionally) -------------------------------
COPY preprocessing.py /app/data_pipeline/preprocessing.py
COPY inference_service.py /app/inference_service.py
COPY training_stats.npy /opt/logibridge/training_stats.npy

# 4. THE MODEL — last layer, so model-only updates rebuild only this layer -
COPY model.tflite /opt/logibridge/model.tflite

ENV MODEL_PATH=/opt/logibridge/model.tflite \
    STATS_PATH=/opt/logibridge/training_stats.npy \
    TRUCK_ID=TRK-01 \
    MQTT_HOST=host.docker.internal \
    MQTT_PORT=1883 \
    ALERT_LOG=/opt/logibridge/alerts.jsonl

CMD ["python", "/app/inference_service.py"]
