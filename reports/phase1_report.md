# LogiEdge — Phase 1 Report

**Scope:** System architecture, deployment justification, and hardware selection
(Components A & B). This is the design phase preceding any code.

## 1. Problem framing

FreightBridge needs on-truck classification of cargo state into Normal / Warning /
Critical for 85 refrigerated trucks, offline-capable, alerting within 90 s of a
fault signature. The pilot must be built to scale to 265 vehicles.

## 2. The four Edge AI constraints (with numbers)

- **Latency.** Fault raises temperature ~1 °C/min; SLA 90 s. Edge inference ≈ 1 µs;
  cloud RTT 300–800 ms healthy but **infinite** during the 35–90 min rural gaps at
  seven documented points ⇒ cloud inference infeasible.
- **Bandwidth.** ~519 MB/truck/day raw (vibration 500 Hz × 3 axes dominates at
  518 MB). Cloud streaming ≈ ₹1,556/truck/month; edge alerts ≈ 10 KB/day ⇒ ~51,000×
  reduction.
- **Connectivity.** Offline-first: full loop runs locally; alert log syncs when
  coverage returns. Connectivity affects *when ops learns*, not *whether the truck
  detects*.
- **Privacy.** On-device inference keeps raw cargo data on the truck; only signed
  alerts leave — a contractual guarantee against third-party access.

## 3. System architecture

![System architecture](scenario_architecture/system_architecture.png)

Sensors → local Mosquitto broker → preprocessing (5-sample MA → 30 s/10 s window →
6 features) → TFLite inference → local alert log; opportunistic cellular sync;
canary OTA down from the ops centre. Full detail in
`scenario_architecture/constraint_analysis.md`.

## 4. Hardware selection — Constraint Triangle

Dominant vertices: **cost** (265-truck scale) and a hard **10 W** power ceiling;
performance is slack. **Recommended: Raspberry Pi 5 + AI HAT+** (₹15,000, 7.5 W,
13 TOPS) — inside both binding constraints with headroom, runs the full
Linux/Docker/Ansible/MQTT stack. Jetson Orin Nano rejected (15 W breaches the AI
budget, 3× cost, over-provisioned). STM32H7 MCU rejected for the pilot (no Docker/
OTA/drift-monitor host). Full argument in `hardware/hardware_justification.md`.

## 5. Arithmetic Intensity & Roofline

45 MFLOPs, 18 MB/inference; Pi 5 CPU 16 GFLOP/s, 12 GB/s. AI = **2.5 FLOP/byte**;
ridge = **1.333 FLOP/byte**; AI > ridge ⇒ **compute-bound**, latency floor
≈ 2.81 ms. Roofline lever: reduce FLOPs (structured pruning) / use INT8 on NEON —
exactly the optimisations pursued in Component F.

## 6. Phase-1 outcome

The design is validated: on-device is the only architecture that meets the 90 s SLA
under rural connectivity, the Pi 5 + AI HAT+ fits cost and power with room to scale,
and the Roofline analysis points the later optimisation work at reducing compute.
