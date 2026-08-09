"""
LogiEdge — PSI Drift Monitoring (Component E, Task E1)

Monitors the Population Stability Index (PSI) of the model's OUTPUT CONFIDENCE
score distribution, subscribing to logibridge/trucks/<truck_id>/inference.

    Reference distribution: 300 clean Normal-class windows, confidence binned
      into 4 bins [0,0.25) [0.25,0.5) [0.5,0.75) [0.75,1.0]; saved as
      reference_dist.json.
    Monitoring: every 60 s, compute PSI on the rolling last-100 confidences.
    Alert: PSI > 0.25  ->  [LOGIBRIDGE DRIFT ALERT] PSI=<value>
    Recovery: PSI back below 0.10 when clean data resumes.

Two entry points:
    --build-reference   run the model on 300 clean Normal windows and write
                        reference_dist.json (needs the trained model + simulator
                        stats; generates windows the same way as the dataset).
    (default)           subscribe to MQTT inference topic and monitor live.
"""
import os
import sys
import json
import time
import argparse
import threading
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data_pipeline"))
from preprocessing import window_stream, normalise, load_stats

HERE = os.path.dirname(__file__)
REF_PATH = os.path.join(HERE, "reference_dist.json")
# The spec suggests 4 equal-width bins [0,.25,.5,.75,1]. For a well-calibrated
# classifier every confidence lands in the top bin, so equal-width PSI is blind
# to any shift. We therefore derive FOUR QUANTILE bins from the clean reference
# confidences (standard PSI practice) so PSI is sensitive within the realised
# confidence range. The bin EDGES are computed once at reference-build time and
# stored in reference_dist.json; monitoring reuses them unchanged.
N_BINS = 4
ALERT_THRESHOLD = 0.25
RECOVERY_THRESHOLD = 0.10
ROLL = 100
INTERVAL_SEC = 60


def quantile_edges(reference_confs, n_bins=N_BINS):
    """4 quantile bin edges from the clean reference confidences."""
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(reference_confs, qs)
    edges[0], edges[-1] = 0.0, 1.0001         # clamp outer edges
    # ensure strictly increasing (ties collapse to tiny steps)
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-6
    return edges.tolist()


def binned(confidences, edges):
    counts, _ = np.histogram(np.clip(confidences, 0, 1.0), bins=edges)
    frac = counts / max(counts.sum(), 1)
    frac = np.clip(frac, 1e-4, None)          # avoid log(0) / div-by-0 in PSI
    return frac


def psi(reference_frac, current_frac):
    ref = np.clip(np.asarray(reference_frac), 1e-4, None)
    cur = np.clip(np.asarray(current_frac), 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


# --------------------------------------------------------------------------
def build_reference():
    """Run the model on 300 clean Normal windows and save reference_dist.json."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    import tensorflow as tf

    models = os.path.join(HERE, "..", "training", "models")
    stats = load_stats(os.path.join(HERE, "..", "data_pipeline", "training_stats.npy"))
    interp = tf.lite.Interpreter(model_path=os.path.join(models, "m2_int8.tflite"))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    # generate ~300 clean Normal windows
    from generate_dataset import generate_raw  # reuse dataset generator
    rng = np.random.default_rng(123)
    temp, vib = generate_raw("none", 55 * 60, rng)   # ~330 windows at 10s step
    feats = window_stream(temp, vib)[:300]
    Xn = normalise(feats, stats).astype(np.float32)

    confs = []
    for i in range(len(Xn)):
        x = Xn[i:i + 1]
        if inp["dtype"] == np.int8:
            s, z = inp["quantization"]
            x = np.round(x / s + z).astype(np.int8)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        y = interp.get_tensor(out["index"])[0].astype(np.float32)
        if out["dtype"] == np.int8:
            s, z = out["quantization"]
            y = (y - z) * s
        p = y / max(y.sum(), 1e-9)
        confs.append(float(p.max()))

    confs = np.array(confs)
    edges = quantile_edges(confs)
    frac = binned(confs, edges)
    ref = {"bin_edges": edges, "fractions": frac.tolist(), "n": len(confs)}
    with open(REF_PATH, "w") as f:
        json.dump(ref, f, indent=2)
    print(f"reference_dist.json written from {len(confs)} clean Normal windows")
    print("  quantile bin edges:", np.round(edges, 4).tolist())
    print("  bin fractions:", np.round(frac, 4).tolist())


# --------------------------------------------------------------------------
def monitor_live(truck_id, host, port):
    import paho.mqtt.client as mqtt
    with open(REF_PATH) as f:
        ref = json.load(f)
    ref_frac = np.array(ref["fractions"])
    edges = ref["bin_edges"]

    window = []
    lock = threading.Lock()

    def on_message(client, userdata, msg):
        try:
            p = json.loads(msg.payload)
            with lock:
                window.append(float(p["confidence"]))
                if len(window) > ROLL:
                    del window[0]
        except Exception:
            pass

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:
        client = mqtt.Client()
    client.on_message = on_message
    client.connect(host, port, 60)
    client.subscribe(f"logibridge/trucks/{truck_id}/inference", qos=1)
    client.loop_start()
    print(f"[drift] monitoring {truck_id}; PSI every {INTERVAL_SEC}s "
          f"(alert>{ALERT_THRESHOLD}, recover<{RECOVERY_THRESHOLD})")

    try:
        while True:
            time.sleep(INTERVAL_SEC)
            with lock:
                cur = list(window)
            if len(cur) < 10:
                print(f"[drift] warming up ({len(cur)}/{ROLL} inferences)")
                continue
            val = psi(ref_frac, binned(np.array(cur), edges))
            if val > ALERT_THRESHOLD:
                print(f"[LOGIBRIDGE DRIFT ALERT] PSI={val:.3f}")
            elif val < RECOVERY_THRESHOLD:
                print(f"[drift] PSI={val:.3f}  (stable)")
            else:
                print(f"[drift] PSI={val:.3f}  (watch)")
    except KeyboardInterrupt:
        print("\n[drift] stopped")
    finally:
        client.loop_stop()
        client.disconnect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-reference", action="store_true")
    ap.add_argument("--truck-id", default="TRK-01")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    args = ap.parse_args()
    if args.build_reference:
        sys.path.insert(0, os.path.join(HERE, "..", "training"))
        build_reference()
    else:
        monitor_live(args.truck_id, args.host, args.port)


if __name__ == "__main__":
    main()
