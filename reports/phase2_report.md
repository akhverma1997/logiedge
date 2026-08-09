# LogiEdge — Phase 2 Report

**Scope:** Sensor pipeline, preprocessing experiments, model training/conversion,
and the optimisation study (Components C, D, F) — the build-and-measure phase.

## 1. Sensor pipeline & MQTT

Three streams (`simulator.py`) publish to a local broker under
`logibridge/trucks/<id>/{temperature|vibration|door}`; the inference service
subscribes and publishes to `.../inference`. All topics QoS 1 (at-least-once;
consumers idempotent on window timestamp). Preprocessing: 5-sample moving average →
30 s/10 s sliding window → 6-feature vector → normalise with frozen
`training_stats.npy` clamped to ±10σ. Feature-level fusion (justification in
`data_pipeline/mqtt_architecture.md`).

## 2. Normalisation experiment (mandatory)

Inference on the validation set with correct stats vs stats shifted +3σ:

| Stats | Accuracy |
|-------|----------|
| Correct (frozen) | 100.00 % |
| Shifted +3σ | ~89–92 % |
| **Degradation** | **≈8–11 pp** |

Confirms that freezing correct normalisation stats is a safety requirement: stats
recomputed from drifting/contaminated live data measurably degrade violation
detection.

## 3. Dataset & model training

Dataset generated from the simulator (Normal 20 min+, Warning `temp_drift`,
Critical `combined`), preprocessed to 6-feature windows. MLP 32→16→3 (ReLU,
softmax) with label smoothing 0.1 for calibrated confidence; 80/20 stratified
split. **Validation accuracy 100 %** (gate 88 %), Class-2 recall 100 %.

## 4. Conversion & three variants

| Variant | Method | Size |
|---------|--------|------|
| M1 FP32 | TFLite float32 | 5.16 KB |
| M2 INT8 | Full INT8 PTQ (≥200 calib samples) | 3.36 KB |
| M3 Pruned+INT8 | 35 % structured pruning + INT8 | 3.36 KB |

## 5. Five-metric benchmark & Pareto

| Variant | Mean lat | p95 | Size | Accuracy | Energy | C2 recall |
|---------|----------|-----|------|----------|--------|-----------|
| M1 FP32 | 1.1 µs | 1.14 µs | 5.16 KB | 100 % | 21.9 µJ | 100 % |
| M2 INT8 | 1.1 µs | 1.25 µs | 3.36 KB | 100 % | 21.9 µJ | 100 % |
| M3 Pruned+INT8 | 1.03 µs | 1.16 µs | 3.36 KB | 100 % | 20.7 µJ | 100 % |

![Pareto chart](optimisation/results/pareto_chart.png)

**Result:** INT8 + 35 % pruning are lossless on this physically-separable task
(bearing failure doubles vibration RMS); size drops 35 % with no accuracy/recall
cost. Pareto frontier = M2/M3 dominating M1.

## 6. Phase-2 outcome

The pipeline runs end-to-end over live MQTT (Normal→no alert, Critical→alert +
local log). The model clears the accuracy and Critical-recall gates, and the
optimisation study identifies **M3 (pruned INT8)** as the deployment choice —
smallest and lowest-energy at equal accuracy. Remaining work (Phase 3 / final):
Docker/OTA demonstration, PSI drift monitoring, Ansible idempotency.
