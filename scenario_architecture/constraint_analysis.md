# LogiEdge — Edge AI Constraint Analysis (Component A, Task A1)

*FreightBridge cold-chain pilot — 85 refrigerated trucks.*

## Latency

A refrigeration failure raises cargo temperature **~1 °C/min**, and the system
must detect and alert within **90 s** of a fault signature. Ninety seconds is a
budget of ~1.5 windows in our 30 s / 10 s sliding pipeline — comfortable **on the
edge**, where end-to-end sense→infer→alert is on the order of tens of
milliseconds (measured per-inference latency ≈ **1 µs** for the INT8 model;
the dominant cost is the 30 s window fill, not compute).

Cloud inference cannot meet this reliably. A healthy rural-India cellular
round-trip is ~300–800 ms — fine in isolation — but FreightBridge's routes lose
signal entirely for **35–90 minutes** at seven documented points. During a gap
the cloud RTT is effectively **infinite**: a fault that develops inside a gap
would go undetected for up to 90 minutes, by which time cargo temperature has
risen tens of degrees. Cloud inference is therefore **infeasible** for the 90 s
SLA. Inference must run on the truck.

## Bandwidth

Per truck, per day:

| Stream | Rate | Readings/day | Raw bytes (4 B/reading) |
|--------|------|--------------|--------------------------|
| Temperature | 1 Hz | 86,400 | 0.35 MB |
| Vibration | 500 Hz × 3 axes | 129,600,000 | 518.4 MB |
| Door | discrete | ~200 events | negligible |
| **Total** | | | **≈ 519 MB / truck / day** |

Streaming raw sensor data to the cloud at **₹0.10/MB** costs **≈ ₹51.9 /
truck / day ≈ ₹1,556 / truck / month**, or **≈ ₹132,000 / month** for the 85-truck
pilot (≈ ₹0.4 M/month at full 265-fleet scale).

The edge approach transmits only **alerts**: ~50 alerts/day × ~200 B ≈ **10 KB /
truck / day**, costing **≈ ₹0.001 / truck / day** — a **~51,000× reduction** in
transmitted volume and cost. The 500 Hz vibration stream in particular *must* be
consumed on-device; shipping it raw is economically absurd.

## Connectivity

A cloud-only system **stops classifying** the moment signal drops: no inference,
no alerting, a 35–90 min blind window on exactly the rural hill routes where a
fault is most likely to go unnoticed (this is the failure mode behind the
₹28-lakh Nashik–Aurangabad spoilage). LogiEdge is **offline-first**: the full
sense→preprocess→infer→alert loop runs locally on the truck against a local MQTT
broker, and Warning/Critical events are written to a **local alert log**. When
cellular coverage returns, the log is drained (synchronised) to the operations
centre. Connectivity affects only *when the ops centre learns* about an alert —
never whether the truck detects it.

## Privacy

FreightBridge's pharmaceutical clients require proof that cargo-condition data
cannot be accessed by unauthorised third parties. **On-device inference** means
raw temperature/vibration traces and the cargo-condition classification **never
leave the truck** — only terse alert records do, and those can be encrypted and
signed on the uplink. There is no cloud data lake of continuous cargo telemetry
to breach, subpoena, or exfiltrate. This is a contractual argument the sales
team can make directly: *the sensitive data physically stays on the vehicle*,
which a cloud-streaming architecture can never claim. It also supports temperature
chain-of-custody: the on-device log is the authoritative, tamper-evident record.
