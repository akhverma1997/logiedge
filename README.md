# LogiEdge — Intelligent Edge AI Platform for Cold-Chain Logistics

Edge AI pipeline for real-time cold-chain monitoring on FreightBridge's
refrigerated trucks. Sensors → local MQTT → preprocessing → on-device TFLite
inference → **Normal / Warning / Critical** classification → local alert log,
fully offline-capable, with INT8/pruned model variants, PSI drift monitoring,
Docker/OTA deployment, and Ansible management.

*BITS Pilani WILP — AIML ZG535 Machine Learning on Edge — Mini-Project (EC-I).*

## Repository layout

```
logibridge/
├── scenario_architecture/   Component A — constraint analysis + architecture diagram
├── hardware/                Component B — Constraint Triangle + Roofline
├── data_pipeline/           Component C — simulator, preprocessing, MQTT, fusion
├── training/                Component D — dataset, MLP training, TFLite convert, pipeline map
├── inference/               Component D — Dockerfile + edge inference service
├── monitoring/              Component E — PSI drift monitor
├── deployment/              Component E — Ansible playbook + OTA strategy
├── optimisation/            Component F — 3 variants benchmark + Pareto
└── reports/                 phase1 / phase2 / final PDFs
```

## Setup

```bash
# native arm64 Python 3.11 venv (Apple Silicon)
python3.11 -m venv .venv
./.venv/bin/pip install tensorflow==2.16.2 tensorflow-model-optimization==0.8.0 \
    tf-keras==2.16.0 "numpy<2.0" scipy matplotlib paho-mqtt psutil pandas scikit-learn
# MQTT broker
brew install mosquitto && mosquitto -c mosquitto.conf   # listener 1883, allow_anonymous
```

> All TF scripts set `TF_USE_LEGACY_KERAS=1` (Keras 2) so the TFLite converter
> works reliably on TF 2.16.

## Run the pipeline (end to end)

```bash
# 1. build dataset + normalisation stats
./.venv/bin/python training/generate_dataset.py
# 2. train FP32 MLP (gate: >88% val accuracy)
./.venv/bin/python training/train_model.py
# 3. convert variants
./.venv/bin/python training/convert_ptq.py        # M1 FP32, M2 INT8
./.venv/bin/python training/prune_quantise.py     # M3 pruned + INT8
# 4. benchmark 3 variants + Pareto chart
./.venv/bin/python optimisation/benchmark.py
# 5. normalisation 3-sigma experiment (Task C2)
./.venv/bin/python data_pipeline/normalisation_experiment.py
# 6. drift monitor reference
./.venv/bin/python monitoring/drift_monitor.py --build-reference
```

## Live demo (3 terminals + broker)

```bash
# terminal 0: broker
mosquitto -c mosquitto.conf
# terminal 1: sensor simulator (choose anomaly)
./.venv/bin/python data_pipeline/simulator.py --anomaly combined
# terminal 2: inference service
MODEL_PATH=training/models/m2_int8.tflite STATS_PATH=data_pipeline/training_stats.npy \
  ./.venv/bin/python inference/inference_service.py
# terminal 3: drift monitor
./.venv/bin/python monitoring/drift_monitor.py
```

See `demo/DEMO_RUNBOOK.md` for the full recorded-demo script.

## Headline results (committed run)

| Variant | Accuracy | Class-2 recall | Size | Mean latency |
|---------|----------|----------------|------|--------------|
| M1 FP32 | 100 % | 100 % | 5.16 KB | ~1.1 µs |
| M2 INT8 | 100 % | 100 % | 3.36 KB | ~1.1 µs |
| M3 Pruned+INT8 | 100 % | 100 % | 3.36 KB | ~1.0 µs |

INT8 + 35 % structured pruning are **lossless** on this physically-separable
task while cutting model size **35 %** → deploy the smallest (M3/M2). Full
reasoning in `reports/final_report.pdf`.
```
