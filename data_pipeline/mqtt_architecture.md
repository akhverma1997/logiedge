# LogiEdge — MQTT Architecture & Data-Fusion Design (Component C)

## 1. Why MQTT on the edge node

The truck edge node runs a **local Mosquitto broker** (`localhost:1883`). Sensors
(temperature, vibration, door) publish to that broker; the inference service
subscribes to it. Nothing in the real-time loop leaves the truck. This is what
makes the system **connectivity-independent** — the entire sense → preprocess →
infer → alert loop runs even when cellular signal is gone (the 35–90 min gaps on
the Nashik–Aurangabad route). The cellular uplink is used only to *drain* the
local alert log opportunistically when coverage returns.

## 2. Topic tree

```
logibridge/
└── trucks/
    └── <truck_id>/                     e.g. TRK-01
        ├── temperature                 1 Hz    sensor -> broker
        ├── vibration                   0.5 Hz  sensor -> broker
        ├── door                        event   sensor -> broker
        └── inference                   ~0.1 Hz inference service -> broker
```

- Publishers: `simulator.py` (temperature, vibration, door).
- Publisher: `inference_service.py` publishes the classification result to
  `logibridge/trucks/<truck_id>/inference` (Task D2 requirement).
- Subscriber: `inference_service.py` subscribes to the three sensor topics;
  `drift_monitor.py` subscribes to the `inference` topic.

## 3. QoS justification (per topic)

| Topic         | QoS | Rationale |
|---------------|-----|-----------|
| `temperature` | 1   | At-least-once. A dropped sample slightly biases the window mean, but the setpoint-breach signal must not be silently lost. Duplicates are harmless — the window aggregates them. |
| `vibration`   | 1   | Same reasoning; bearing-wear signatures are transient and must survive one broker hiccup. |
| `door`        | 1   | Door events are rare and each one matters for chain-of-custody; at-least-once guarantees delivery, duplicates are de-duped by timestamp. |
| `inference`   | 1   | The classification result drives alerting. QoS 2 (exactly-once) is unnecessary because an alert is idempotent (keyed by window timestamp) and QoS 2 adds a 4-way handshake we don't need on a constrained device. |

QoS 0 is rejected everywhere in the real-time path: on a resource-constrained
edge node a momentary broker backlog would silently drop safety-relevant
samples. QoS 2 is rejected because its overhead buys us nothing here — our
consumers are idempotent on window timestamp.

## 4. Preprocessing rationale (Task C2)

1. **5-sample moving average** removes single-sample sensor spikes (electrical
   noise on the 12 V truck supply, compressor switching transients) before any
   feature is computed, so a lone glitch cannot trip a Critical alert.
2. **30 s window, 10 s step** gives 3× overlap: a fault that appears mid-window
   is caught by the next window ≤10 s later, well inside the 90 s SLA, while the
   30 s span is long enough to estimate a stable rate-of-change and kurtosis.
3. **Rate-of-change (°C/min)** is the single most predictive Warning feature —
   the spec states a failing unit rises ~1 °C/min, so a positive slope is an
   *early* signal that precedes an absolute breach.
4. **Normalisation from frozen stats** (`training_stats.npy`, computed once from
   10 min of clean Normal output): if we recomputed mean/std from live data, a
   slow drift would be normalised *away* — the model would go blind to exactly
   the fault we care about. Freezing the stats is a safety requirement, not an
   optimisation. (The mandatory 3σ-shift experiment quantifies this.)

## 5. Data fusion choice (Task C3) — feature-level

We fuse at the **feature level**: each sensor is windowed and reduced to its own
features independently, then the per-sensor features are **concatenated** into
one 6-value joint vector `[temp_mean, temp_std, temp_roc, vib_rms, vib_peak,
vib_kurtosis]` before the classifier.

**Why not data-level (raw concatenation)?** The streams are at different rates
(1 Hz vs 0.5 Hz) and different physical units/scales (°C vs g). Concatenating raw
samples would force resampling and let the higher-rate, larger-magnitude stream
dominate, and it would hand the model a very high-dimensional, noisy input —
wasteful on a device with a 10 W / few-GFLOP budget.

**Why not decision-level (vote of two models)?** The *Critical* class is defined
by a **cross-sensor** signature (temperature breach **and/or** refrigeration
failure vibration, and the `combined` mode couples them). Two independent
per-sensor classifiers voting late would miss the correlation between a rising
temperature and a bearing-wear vibration that *together* mean compressor failure.
Feature-level fusion keeps both signals in one vector so the model can learn the
joint boundary, at a fraction of the compute of running two models.
```
