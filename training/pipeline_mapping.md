# LogiEdge — 10-Stage Edge ML Pipeline Mapping (Component D, Task D3)

Each stage mapped to what actually happens in LogiEdge (not generic).

| # | Pipeline stage | LogiEdge specifics |
|---|----------------|--------------------|
| 1 | **Data acquisition** | Three MQTT streams on the truck: temperature (1 Hz), vibration RMS (0.5 Hz effective, from a 500 Hz 3-axis sensor pre-reduced), and discrete door events, published by `simulator.py` (stand-in for real sensor ICs) to the local Mosquitto broker. |
| 2 | **Data cleaning / filtering** | A causal **5-sample moving average** on temperature and vibration in `preprocessing.py` removes single-sample spikes (12 V supply transients, compressor switching) before any feature is computed. |
| 3 | **Feature engineering** | Per **30 s window, 10 s step**, a 6-value vector: temp mean, temp std, temp rate-of-change (°C/min via least-squares slope), vibration RMS, vibration peak, vibration kurtosis. Rate-of-change is the key early-Warning feature. |
| 4 | **Data fusion** | **Feature-level** fusion: per-sensor features concatenated into one 6-vector (justified vs data-/decision-level in `mqtt_architecture.md`). |
| 5 | **Normalisation** | `(x−mean)/std` using **frozen** stats in `training_stats.npy` (computed once from 10 min clean Normal), clamped to ±10σ. Never recomputed from live data, so a slow drift is not normalised away. |
| 6 | **Model training** | 2-hidden-layer MLP (32→16→3, ReLU, softmax) trained in `train_model.py` with label smoothing (0.1) for calibrated confidence; 80/20 stratified split; **94.6 % val accuracy** (gate 88 %). |
| 7 | **Model conversion / optimisation** | `convert_ptq.py` → FP32 TFLite (M1) and Full **INT8 PTQ** (M2, ≥200 calibration samples). `prune_quantise.py` → **35 % structured pruning + INT8** (M3). |
| 8 | **Packaging / containerisation** | `inference/Dockerfile` (`python:3.11-slim`); pip layers before `COPY model.tflite`; `MODEL_PATH` env var selects variant without rebuild. |
| 9 | **Deployment (OTA)** | `deployment/logibridge_deploy.yml` — 7-task idempotent Ansible playbook pulls the image from a local registry and (re)starts the container; **canary** OTA strategy (Task E3). Layer-cache means a model-only update ships only the ~KB model layer. |
| 10 | **Monitoring / lifecycle** | `monitoring/drift_monitor.py` computes **PSI** on the output-confidence distribution over a rolling 100 inferences every 60 s; alerts at PSI > 0.25, recovers < 0.10; subscribes to the `inference` MQTT topic. Alerts logged locally and synced to the ops centre. |
