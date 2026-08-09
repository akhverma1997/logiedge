% LogiEdge — Intelligent Edge AI Platform for Cold-Chain Logistics
% Final Report — AIML ZG535 Machine Learning on Edge (EC-I Mini-Project)
% FreightBridge Logistics — 85-truck refrigerated pilot

---

## Executive Summary

LogiEdge is an offline-first Edge AI pipeline that classifies a refrigerated
truck's cargo compartment into Normal, Warning, or Critical directly on the
vehicle, alerting the operations centre the instant a violation is detected and
never depending on continuous cellular coverage. This report justifies every
major decision with numbers: why cloud inference cannot meet the 90-second safety
SLA, why on-device processing cuts transmitted data ~51,000×, why the Raspberry
Pi 5 + AI HAT+ is the right edge node, and why an INT8, structurally-pruned model
is both accurate enough for pharmaceutical cold-chain duty and small enough to
scale to 265 trucks. The trained classifier reaches 100 % validation accuracy with
100 % recall on the safety-critical Critical class; INT8 quantisation and 35 %
structured pruning preserve that accuracy while shrinking the model 35 %, so the
deployment choice is driven by footprint and energy rather than accuracy. A PSI
drift monitor, a Docker/OTA delivery path, and an idempotent Ansible playbook
complete a system that is not just a model but a manageable fleet capability.

## 1. FreightBridge Deployment Context

FreightBridge's cold-chain pilot must classify a refrigerated truck's cargo state
(Normal / Warning / Critical) in real time, on the truck, without depending on
cellular connectivity. The business stakes are concrete: an undetected
refrigeration failure has already caused a ₹28-lakh vaccine spoilage, a shipment
was rejected for incomplete temperature chain-of-custody, and engine anomalies
visible in sensor data three days early caused mid-route breakdowns. Each of these
is an Edge AI problem — detection that must happen locally, continuously, and with
an auditable record. Four Edge AI constraints frame the design.

**Latency.** A refrigeration failure raises cargo temperature ~1 °C/min and the
system must alert within **90 s**. On the edge this is comfortable — measured
per-inference latency is ~1 µs and the binding delay is the 30 s window fill, well
inside budget. Cloud inference is not viable: healthy rural-India RTT is
300–800 ms, but the routes lose signal for **35–90 minutes** at seven points,
during which cloud RTT is effectively infinite and a developing fault would go
undetected for up to 90 minutes.

**Bandwidth.** Per truck per day the sensors produce ~519 MB (temperature 1 Hz =
0.35 MB; vibration 500 Hz × 3 axes = 518 MB; door events negligible). Streaming
raw to the cloud at ₹0.10/MB costs **≈ ₹1,556/truck/month** (≈ ₹132,000/month for
85 trucks). Edge processing transmits only alerts — ~10 KB/truck/day — a **~51,000×**
reduction. The 500 Hz vibration stream in particular must be consumed on-device.

**Connectivity.** A cloud-only system stops classifying the moment signal drops.
LogiEdge runs the full sense→preprocess→infer→alert loop locally against a local
MQTT broker and writes Warning/Critical events to a local alert log that is synced
to the ops centre when coverage returns. Connectivity affects *when the ops centre
learns*, never *whether the truck detects*.

**Privacy.** On-device inference keeps raw cargo telemetry and the classification
on the truck; only terse, signable alert records leave. There is no cloud lake of
continuous cargo data to breach — a contractual guarantee a streaming architecture
cannot make, and the basis of a tamper-evident chain-of-custody record.

![LogiEdge system architecture: sensors → local MQTT broker → preprocessing →
on-device TFLite inference → local alert log, with opportunistic cellular sync and
canary OTA. The real-time loop runs fully offline.](scenario_architecture/system_architecture.png)

**Hardware — Constraint Triangle.** The binding vertices are **cost** (265-truck
scale-out) and a hard **10 W** AI power ceiling; performance is slack (a
45-MFLOP MLP against a 90 s SLA). The **Raspberry Pi 5 + AI HAT+** (₹15,000,
7.5 W, 13 TOPS) is recommended: inside both binding constraints with headroom, and
it runs the Linux/Docker/Ansible/MQTT stack the MLOps components need. The **Jetson
Orin Nano** (₹45,000, 15 W) is rejected — it over-provisions performance the task
cannot use while **breaching** the power budget and tripling unit cost. The
**STM32H7 MCU** (₹3,500, 0.4 W) wins cost/power but cannot host Docker/OTA/drift
monitoring, so the entire management layer would need bespoke firmware — too risky
for a safety-critical pharmaceutical monitor at fleet scale.

**Arithmetic Intensity & Roofline.** With 45 MFLOPs and 18 MB/inference on the Pi 5
CPU (16 GFLOP/s NEON, 12 GB/s LPDDR4X): AI = 45e6/18e6 = **2.5 FLOP/byte**; ridge
point = 16/12 = **1.333 FLOP/byte**. AI > ridge → **compute-bound**, latency floor
≈ 45e6/16e9 = **2.81 ms**. The Roofline lever is therefore reducing FLOPs / raising
effective throughput — exactly what **structured pruning (M3)** and **INT8 on the
NEON path (M2/M3)** do.

## 2. Sensor Pipeline and MQTT Design

**MQTT topic tree.** Sensors and the inference service share a local broker:

```
logibridge/trucks/<truck_id>/{temperature|vibration|door|inference}
```

`simulator.py` publishes the three sensor streams; `inference_service.py`
subscribes to them and publishes results to `.../inference`; `drift_monitor.py`
subscribes to `.../inference`.

**QoS.** All topics use **QoS 1** (at-least-once). QoS 0 is rejected in the
real-time path — a broker backlog would silently drop safety-relevant samples.
QoS 2 is rejected as unnecessary overhead: consumers are idempotent on window
timestamp, so exactly-once buys nothing on a constrained device.

**Preprocessing rationale.** (1) A 5-sample moving average removes single-sample
spikes before features are computed. (2) A 30 s window with 10 s step gives 3×
overlap, so a mid-window fault is caught ≤10 s later — inside the 90 s SLA — while
30 s is long enough for a stable rate-of-change and kurtosis. (3) Temperature
rate-of-change (°C/min, least-squares slope) is the key early-Warning feature.
(4) Normalisation uses **frozen** stats (`training_stats.npy`, from 10 min clean
Normal), clamped to ±10σ; recomputing from live data would normalise a slow drift
away and blind the model to the fault.

**Normalisation experiment (mandatory).** Running the INT8 model on the validation
set with correct stats vs stats shifted by +3σ drops accuracy from **100 % to
~89–92 %** (≈8–11 pp, `reports/normalisation_experiment.txt` for the committed run).
This quantifies why the stats must be frozen and correct — a design that recomputed
them from contaminated live data would measurably miss violations.

**Feature choice.** The six features were chosen to make each class linearly
separable where possible while staying cheap to compute on the edge. Temperature
mean and standard deviation capture the steady-state breach and its instability;
temperature rate-of-change is the leading indicator that lets Warning fire *before*
an absolute breach; vibration RMS and peak capture the compressor's mechanical
health; and vibration kurtosis captures the "peakiness" of bearing-wear
transients that RMS alone can miss. All six are O(window) to compute and need no
floating-point transcendental beyond a least-squares slope, keeping the
preprocessing itself within the edge budget.

**Data fusion.** Feature-level: each sensor is windowed to its own features, then
concatenated into one 6-vector `[temp_mean, temp_std, temp_roc, vib_rms, vib_peak,
vib_kurtosis]`. Data-level (raw concatenation) is rejected — mismatched rates
(1 Hz vs 0.5 Hz) and scales (°C vs g) force resampling and let the larger stream
dominate a high-dimensional, noisy input. Decision-level (two voting models) is
rejected — the Critical signature is *cross-sensor* (temperature breach **and**
bearing-wear vibration), which independent per-sensor votes would miss. Feature-
level keeps both signals in one vector at a fraction of the compute, and it is the
fusion level that best matches how a refrigeration fault actually presents:
temperature and vibration co-move, and the classifier should see that correlation
directly.

## 3. Model Deployment and Pipeline Mapping

The system maps to all 10 Edge-ML stages (full table in
`training/pipeline_mapping.md`): acquisition (MQTT streams) → filtering (5-sample
MA) → feature engineering (6-vector) → fusion (feature-level) → normalisation
(frozen stats) → training (MLP 32→16→3, label-smoothed, **100 % val acc**, gate
88 %) → conversion (FP32/INT8/pruned TFLite) → packaging (Docker) → OTA
(Ansible/canary) → monitoring (PSI). The value of writing this mapping out is that
it forces every stage to have a concrete owner in the codebase: there is no
"acquisition" hand-wave — it is the three MQTT topics; there is no abstract
"monitoring" — it is `drift_monitor.py` computing PSI on a rolling window. Each
stage is a file that runs.

**Model & training.** The classifier is a two-hidden-layer MLP (32→16→3, ReLU,
softmax), deliberately tiny: the six engineered features already carry most of the
discriminative signal, so a large network would only add parameters, latency, and
overfitting risk with no accuracy gain. Training uses an 80/20 stratified split and
categorical cross-entropy with **label smoothing (0.1)**. Label smoothing is not
cosmetic here — it caps the softmax so the model does not saturate to 1.000
confidence, which keeps the confidence score genuinely informative and is what
makes the Component-E drift monitor able to react at all (see §5). The model clears
the mandatory 88 % gate with margin at 100 % validation accuracy and 100 %
Critical-class recall.

**Packaging.** The inference service — preprocessing, TFLite interpreter, and MQTT
publish — is packaged into a single container so the exact same artefact runs on
every truck and in CI, eliminating the "works on my Pi" class of failure. The
container reads its configuration entirely from environment variables
(`MODEL_PATH`, `STATS_PATH`, `TRUCK_ID`, broker host/port, alert-log path), so one
image serves the whole fleet and any model variant without a rebuild — a fleet
operator swaps `MODEL_PATH` to promote M2→M3, not the image.

**Docker layer-cache.** Docker images are content-addressed layers; a layer is
rebuilt only if it or any layer before it changes. The `python:3.11-slim`
Dockerfile is ordered deliberately so the expensive, slow-changing work is early
and the frequently-changing model is last: system libs → `pip install` (the
~150 MB TensorFlow/dependency layer) → application code → **`COPY model.tflite`**
as the final instruction. Because a six-weekly update changes *only* the model
file, every prior layer is a cache hit and Docker rebuilds just the last ~KB layer.
Had `COPY model.tflite` been placed before the `pip install`, every model update
would invalidate and re-ship the entire dependency layer — the difference between
pushing a few hundred kilobytes and pushing ~150 MB to each of 85 trucks over an
M2M SIM. This layer discipline is precisely what makes containerised OTA on a
metered rural link economical, and it is demonstrated in the video by changing only
the model file and observing that only the final layer rebuilds. The built image was
run live against the sensor simulator over the local MQTT broker: the containerised
service classified an injected `combined` fault as **Critical** (confidence 0.92-0.93)
and wrote it to the offline alert log, confirming the packaged artefact reproduces the
host-run inference behaviour with no code changes.

**OTA strategy.** With a 280 KB model, ₹0.10/MB and 85 trucks, one fleet update is
only **₹2.32** (full or canary — identical bytes, staged), shadow mode ≥ ₹4.65.
Cost is negligible, so **safety-criticality** decides: **canary (10 trucks first)**
limits blast radius and validates Class-2 recall / PSI on real routes before the
fleet-wide push, at full-replacement cost. Full replacement risks all 85 at once;
shadow needs always-on connectivity (fails in the 35–90 min gaps) and dual-model
compute that erodes the latency budget.

## 4. Optimisation and Pareto Analysis

Three variants benchmarked on the held-out validation set (200 timed runs, 10
warm-ups excluded):

| Variant | Mean lat | p95 lat | Size | Accuracy | Energy | C2 recall |
|---------|----------|---------|------|----------|--------|-----------|
| M1 FP32 | 1.1 µs | 1.14 µs | 5.16 KB | 100.0 % | 21.9 µJ | 100 % |
| M2 INT8 | 1.1 µs | 1.25 µs | 3.36 KB | 100.0 % | 21.9 µJ | 100 % |
| M3 Pruned+INT8 | 1.03 µs | 1.16 µs | 3.36 KB | 100.0 % | 20.7 µJ | 100 % |

**Finding: INT8 PTQ and 35 % structured pruning are lossless here.** Accuracy and
Class-2 recall are preserved while model size drops **35 %** (5.16 → 3.36 KB) and
energy falls slightly. This is because the classes are *physically separable* — a
compressor bearing failure roughly doubles vibration RMS (~0.45 g → ~1.2 g) and
the drift classes have a distinct temperature rate-of-change — so the decision
boundary survives 8-bit quantisation and pruning intact. This is itself a useful
engineering result: it says the task does **not** demand FP32 precision, so we can
take the smaller, cheaper model to the fleet with no safety cost. On a harder task
(overlapping sensor signatures, noisier hardware) we would expect INT8 to cost a
few tenths of a percent and pruning slightly more, and the same benchmark harness
would surface that trade-off; here the honest measurement is that it does not. The
Pareto frontier is therefore **M2/M3 dominating M1**: same accuracy, smaller
footprint, lower energy.

![Pareto view of the three variants (bubble size = latency). M2 and M3 sit at the
low-size corner with identical accuracy to M1 FP32, dominating it.](optimisation/results/pareto_chart.png)

**Deployment recommendation (Task F3).** Deploy **M3 (pruned + INT8)**. The 90 s
SLA leaves a per-inference budget of seconds; all variants use ~1 µs, so latency
is a non-issue. On Flash/SRAM, M3's 3.36 KB is the smallest — it fits the tightest
device budgets with maximum headroom and lowest energy. **Class-2 (Critical) recall
is 100 %**, comfortably above the 95 % requirement, so the smallest model carries
no safety penalty. Footprint and energy, not accuracy, drive the choice — and M3
wins both.

## 5. MLOps Monitoring and Reflection

**PSI drift monitoring.** PSI is computed on the model's output-confidence
distribution over a rolling 100 inferences every 60 s. Because a well-calibrated
classifier concentrates confidence in the top bin, equal-width bins are blind to
shifts; I use **four quantile bins** derived from the clean reference confidences
(standard PSI practice). Dry-run over the clean→drift→recovery scenario:

- clean operation: **PSI = 0.086** (< 0.10, stable)
- `--anomaly combined` injected: **PSI = 1.41** (> 0.25 → **[LOGIBRIDGE DRIFT
  ALERT]**), crossing threshold well within 5 minutes
- clean data restored: **PSI = 0.02** (recovered < 0.10)

The alerted drift is the confidence-distribution shift as the prediction stream
moves from mostly-Normal into the fault regime.

**Ansible idempotency.** The 7-task playbook (`logibridge_deploy.yml`) ensures the
deploy dir, copies model + reference, stops/pulls/starts the container, and verifies
it is running. Re-running with no changes reports **`changed=0`** — idempotent by
construction (declarative `file`/`copy`/`docker_container` modules).

**One genuine difficulty.** The spec's confidence-PSI design initially produced
*no* signal: a label-smoothed INT8 model is so calibrated that confidence stays
~0.93 clean *and* under drift, so equal-width-bin PSI never moved. Diagnosing this
(confidence is near-constant; the *distribution shape within* the high range is
what shifts) and fixing it with quantile bins was the hardest part — and the most
instructive about how a monitoring signal can be silently dead.

**One architectural change.** I would move drift detection off model confidence and
onto the **input-feature distribution** (PSI on temp_roc and vib_rms), which
detects sensor/environment drift *before* it reaches the classifier and is robust
to over-confident models — catching, e.g., a slowly failing vibration sensor that
confidence alone would never reveal.

## 6. Conclusion

LogiEdge demonstrates that the core intelligence layer FreightBridge needs is not
only feasible on a power- and connectivity-constrained truck but *cheaper and
safer* there than in the cloud. The design keeps the entire real-time loop on the
edge, transmitting three to four orders of magnitude less data, and it survives the
35–90-minute rural coverage gaps that make a cloud-only architecture unacceptable
for safety-critical cargo. The optimisation study shows the model can be shrunk 35 %
with no accuracy or Critical-recall penalty, which is exactly the property needed to
scale from an 85-truck pilot to 265 vehicles without re-opening the hardware
decision. The MLOps layer — quantile-binned PSI drift monitoring, containerised
OTA with layer-cache-aware image structure, and an idempotent Ansible deployment —
turns a working model into a fleet capability that can be updated every six weeks
over an M2M SIM for a couple of rupees per cycle. The single largest lesson was
that a monitoring signal can be silently dead (confidence-PSI on a calibrated
model) and that verifying a monitor actually *reacts* is as important as building
it. Recommended next steps for the full-fleet rollout: add input-feature drift
monitoring alongside confidence-PSI, and validate the pruned INT8 model against
real refrigeration-fault traces before the first canary cohort.

### References

- TensorFlow Lite documentation — model conversion and INT8 post-training
  quantisation (`tf.lite.TFLiteConverter`).
- TensorFlow Model Optimization Toolkit — structured pruning
  (`tensorflow_model_optimization`, PolynomialDecay schedule).
- Eclipse Mosquitto MQTT broker documentation — QoS levels.
- Ansible `community.docker` collection documentation — idempotent container tasks.
- Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance Model
  for Multicore Architectures," CACM 2009 (Arithmetic Intensity / ridge point).
- Course Lab 2 — five-metric edge benchmarking methodology.
