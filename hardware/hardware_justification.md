# LogiEdge — Hardware Selection & Justification (Component B)

## Task B1 — Constraint Triangle

The Constraint Triangle trades **Performance ↔ Power ↔ Cost**. No edge node wins
all three; you pick the vertex the deployment is dominated by and accept the
trade on the others.

| Option | Hardware | Cost/truck | TDP | Performance |
|--------|----------|-----------|-----|-------------|
| 1 | Raspberry Pi 5 (8 GB) + AI HAT+ (13 TOPS Hailo-8L) | ~₹15,000 | 7.5 W | Ample (13 TOPS NPU) |
| 2 | Jetson Orin Nano Super (67 TOPS) | ~₹45,000 | 15 W | Very high (overkill) |
| 3 | STM32H7 MCU + sensor ICs | ~₹3,500 | 0.4 W | Minimal (no NPU) |

**Dominant constraint vertex for this deployment: COST**, tightly bounded by a
hard **POWER** ceiling. This is a fleet play — a successful pilot scales from 85
to **265 trucks** — so per-unit cost multiplies by 265, while the on-truck power
budget is a fixed **10 W for AI** off a 12 V supply via a DC-DC converter.
Performance, by contrast, is *not* the binding constraint: our model is tiny
(45 MFLOPs/inference, sub-millisecond) and the SLA is a generous 90 s.

**Recommended: Option 1 — Raspberry Pi 5 + AI HAT+.**

**Argument for Option 1.** It sits inside the 10 W AI budget (7.5 W), costs
₹15,000 (₹1.275 M for the pilot, ₹3.98 M at full scale — viable), and its 13 TOPS
Hailo-8L is orders of magnitude more than a 45-MFLOP MLP needs, leaving huge
headroom for the roadmap (adding camera-based load inspection, more sensors). It
runs a full Linux + Docker + MQTT stack, which is exactly the MLOps story in
Components D–E (containerised OTA, Ansible, drift monitoring). It hits every
requirement with margin on the two binding constraints.

**Against Option 2 (Jetson Orin Nano).** 67 TOPS is wildly over-provisioned for
a 45-MFLOP model — we would pay **3× the unit cost** (₹45,000 → ₹11.9 M at full
scale, ₹9 M more than the Pi) and burn **15 W**, which **exceeds the 10 W AI
budget** and stresses the truck's DC-DC converter. You buy performance the
deployment cannot use, on the two axes (cost, power) that actually bind. Rejected.

**Against Option 3 (STM32H7 MCU).** At ₹3,500 and 0.4 W it wins cost and power
outright, and for the *inference itself* it could work. But it fails the **system**
requirements: no Linux, so no Docker container, no Ansible OTA, no rolling PSI
drift monitor as built in Components D–E — the entire MLOps management layer the
brief demands would have to be re-engineered as bare-metal firmware, and OTA on
an MCU is far riskier for a safety-critical pharmaceutical monitor. Its Flash/SRAM
also constrain future growth. The ₹11,500/truck saving is real but does not
justify losing the manageability that keeps 265 trucks updatable and monitorable.
Rejected for the pilot; worth revisiting only if a mature, locked-down model is
ever frozen for cost-down at full scale.

## Task B2 — Arithmetic Intensity & Roofline

Model: **45 MFLOPs/inference**, **18 MB data/inference** (weights + activations).
Raspberry Pi 5 CPU: **16 GFLOP/s** (NEON SIMD), **12 GB/s** LPDDR4X.

- **Arithmetic Intensity** = 45×10⁶ FLOP / 18×10⁶ B = **2.5 FLOP/byte**
- **Ridge point** (machine balance) = 16 GFLOP/s ÷ 12 GB/s = **1.333 FLOP/byte**
- AI (2.5) **>** ridge (1.333) → the model is **COMPUTE-BOUND** on this CPU.
- Attainable performance = min(16, 2.5 × 12) = **16 GFLOP/s** (at the compute roof).
- Compute-bound latency floor = 45×10⁶ / 16×10⁹ = **≈ 2.81 ms**
  (the memory-transfer floor, 18 MB / 12 GB/s = 1.5 ms, is lower, confirming
  compute — not bandwidth — is the ceiling here).

**Optimisation implied by the Roofline.** Since we are compute-bound, the lever
is **reducing FLOPs / raising effective compute throughput**, not cutting data
movement. Concretely: (1) **structured pruning** (variant M3) removes ~35% of the
multiply-accumulates, moving the point left toward the ridge and lowering the
compute-bound latency; (2) **INT8 quantisation** (M2/M3) lets the NEON path do
more MACs per cycle than FP32, raising the effective compute roof. Both attack the
binding (compute) axis. (Offloading to the HAT+ NPU removes the CPU roofline
entirely, but the point of B2 is the CPU-only analysis.)

> Note: had the model been below the ridge point (AI < 1.333) it would be
> **memory-bandwidth bound**, and the right move would instead be to shrink the
> 18 MB working set — which INT8 also does (~4×). The measured tiny footprint of
> our actual model means in practice latency is dominated by window fill, not
> either roof; this analysis uses the brief's stated 45 MFLOP / 18 MB figures.
