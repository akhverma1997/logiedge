# LogiEdge — OTA Update Strategy Selection (Component E, Task E3)

## Given (from the problem statement)
- Update cadence: every **6 weeks**
- Model file: **280 KB** (INT8 TFLite)
- Link: M2M SIM at **₹0.10 / MB**
- Fleet: **85 trucks** (pilot)

280 KB = 0.2734 MB. One truck download = 0.2734 × ₹0.10 = **₹0.02734**.

## Bandwidth cost per update cycle

| Strategy | What is transferred | Cost / cycle | Annual (~8.67 cycles) |
|----------|---------------------|-------------|------------------------|
| **Full replacement** | 280 KB to all 85 trucks at once | 85 × 0.2734 MB × ₹0.10 = **₹2.32** | ₹20.14 |
| **Canary (10 → 75)** | 280 KB to 10 trucks, validate, then to remaining 75 | ₹0.27 + ₹2.05 = **₹2.32** | ₹20.14 |
| **Shadow mode** | New model pushed to all 85 **and run in parallel** with the old model; both sets of predictions telemetered back for comparison | ≥ 2 × ₹2.32 = **₹4.65+** (download + continuous result telemetry) | ₹40.29+ |

The raw download cost is **identical** for full vs canary (same total bytes, just
staged). Shadow mode roughly doubles it and adds ongoing telemetry, because both
models run and their outputs are streamed back for the comparison window.

## Recommendation: **Canary (10 trucks first)**

The bandwidth numbers are trivial at 280 KB — **₹2.32 per cycle for the whole
fleet** — so cost is *not* the deciding factor. Safety-criticality is. For a
pharmaceutical cold-chain monitor, the real risk of an OTA update is shipping a
regressed model that **misses a Critical event** (a ₹28-lakh-class spoilage), and
that risk dwarfs a ₹2 bandwidth line item.

- **Canary** limits blast radius: a bad model reaches only 10 trucks, and its
  Class-2 recall / PSI drift can be validated on those 10 (against the live
  drift monitor) before the remaining 75 are updated. Given rural connectivity,
  the 10 canaries also surface any download/OTA-plumbing failure on real routes
  before a fleet-wide push. Cost is identical to full replacement.

- **Against full replacement:** same cost, but a regression hits all 85 trucks
  simultaneously — unacceptable when a missed breach spoils an entire load. No
  validation gate.

- **Against shadow mode:** shadow is the *safest* for validation (it never lets
  the new model act until proven), but it needs **both models resident and
  running** on the edge node and **continuous result telemetry** over the M2M
  link — exactly the always-connected assumption that fails in the 35–90 min
  rural coverage gaps. On a device chosen for a tight power/compute budget,
  running two models in parallel also erodes the 90 s latency headroom. Shadow
  is appropriate for a data-centre A/B test, not a power- and connectivity-
  constrained truck.

**Canary** gives most of shadow's safety (staged validation on real trucks) at
full-replacement's cost, without the always-on connectivity or dual-model
compute burden. That is the right fit for this deployment.
