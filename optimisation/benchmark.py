"""
LogiEdge — Five-Metric Benchmarking (Component F, Task F2 + F3)

Benchmarks the three variants on the held-out validation set:

    M1  m1_fp32.tflite
    M2  m2_int8.tflite
    M3  m3_pruned_int8.tflite

Metrics (per variant):
    1. mean inference latency (ms)  — 200 runs, first 10 warm-up excluded
    2. p95 inference latency (ms)
    3. model file size (KB)
    4. classification accuracy on held-out validation set (%)
    5. energy per inference (mJ) — E = P * t, P from psutil CPU% * laptop TDP

Also computes per-class recall (Class 2 / Critical recall must exceed 95% on
the recommended variant, Task F3) and writes:
    optimisation/results/benchmark_results.csv
    optimisation/results/pareto_chart.png
"""
import os
import sys
import time
import json
import numpy as np
import psutil

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")   # match training-time Keras
import tensorflow as tf

HERE = os.path.dirname(__file__)
MODELS = os.path.join(HERE, "..", "training", "models")
RESULTS = os.path.join(HERE, "results")

LAPTOP_TDP_W = 20.0          # single-inference power estimate scale (documented)
N_RUNS = 200
N_WARMUP = 10

VARIANTS = [
    ("M1_FP32", "m1_fp32.tflite"),
    ("M2_INT8", "m2_int8.tflite"),
    ("M3_Pruned_INT8", "m3_pruned_int8.tflite"),
]


def load_interp(path):
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    return interp


def quantise_input(x, inp):
    if inp["dtype"] == np.int8:
        s, z = inp["quantization"]
        return np.round(x / s + z).astype(np.int8)
    return x.astype(np.float32)


def dequant_output(y, out):
    if out["dtype"] == np.int8:
        s, z = out["quantization"]
        return (y.astype(np.float32) - z) * s
    return y.astype(np.float32)


def evaluate(path, Xval, yval):
    interp = load_interp(path)
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    # accuracy + confusion
    preds = []
    for i in range(len(Xval)):
        x = quantise_input(Xval[i:i + 1], inp)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        y = dequant_output(interp.get_tensor(out["index"])[0], out)
        preds.append(int(np.argmax(y)))
    preds = np.array(preds)
    acc = float(np.mean(preds == yval))

    # per-class recall
    recalls = {}
    for c in range(3):
        mask = yval == c
        recalls[c] = float(np.mean(preds[mask] == c)) if mask.any() else 0.0

    # latency: repeatedly infer one sample (200 timed runs, 10 warm-up excluded).
    # Each single invoke is sub-microsecond for this tiny MLP, below perf_counter
    # resolution, so we time a small INNER BLOCK of invokes per sample and divide
    # — this yields a stable per-inference figure without rounding to zero.
    x = quantise_input(Xval[:1], inp)
    inner = 50
    lat = []
    proc = psutil.Process()
    proc.cpu_percent(None)                      # prime
    for r in range(N_RUNS + N_WARMUP):
        t0 = time.perf_counter()
        for _ in range(inner):
            interp.set_tensor(inp["index"], x)
            interp.invoke()
            interp.get_tensor(out["index"])
        dt = (time.perf_counter() - t0) * 1000.0 / inner    # ms per inference
        if r >= N_WARMUP:
            lat.append(dt)
    lat = np.array(lat)
    mean_ms = float(lat.mean())
    p95_ms = float(np.percentile(lat, 95))

    # energy per inference: E = P * t ; P = TDP * CPU-utilisation-fraction
    cpu_frac = min(proc.cpu_percent(None) / 100.0, 1.0)
    cpu_frac = max(cpu_frac, 0.05)              # floor so we never report 0 mJ
    power_w = LAPTOP_TDP_W * cpu_frac
    energy_mj = power_w * (mean_ms / 1000.0) * 1000.0   # W * s -> mJ

    size_kb = os.path.getsize(path) / 1024.0
    return {
        "variant": None,
        "mean_latency_ms": round(mean_ms, 5),
        "mean_latency_us": round(mean_ms * 1000.0, 2),
        "p95_latency_ms": round(p95_ms, 5),
        "p95_latency_us": round(p95_ms * 1000.0, 2),
        "size_kb": round(size_kb, 2),
        "accuracy_pct": round(acc * 100, 2),
        "energy_mj": round(energy_mj, 5),
        "energy_uj": round(energy_mj * 1000.0, 2),
        "recall_class0": round(recalls[0] * 100, 2),
        "recall_class1": round(recalls[1] * 100, 2),
        "recall_class2": round(recalls[2] * 100, 2),
    }


def main():
    os.makedirs(RESULTS, exist_ok=True)
    Xval = np.load(os.path.join(MODELS, "val_X.npy"))
    yval = np.load(os.path.join(MODELS, "val_y.npy"))

    rows = []
    for name, fname in VARIANTS:
        path = os.path.join(MODELS, fname)
        if not os.path.exists(path):
            print(f"SKIP {name}: {fname} missing (run conversion scripts first)")
            continue
        r = evaluate(path, Xval, yval)
        r["variant"] = name
        rows.append(r)
        print(f"{name:16} acc={r['accuracy_pct']:5.2f}%  "
              f"lat={r['mean_latency_us']:6.1f}us p95={r['p95_latency_us']:6.1f}us  "
              f"size={r['size_kb']:.1f}KB  E={r['energy_uj']:.1f}uJ  "
              f"C2recall={r['recall_class2']:.1f}%")

    # CSV
    import csv
    csv_path = os.path.join(RESULTS, "benchmark_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {csv_path}")

    make_pareto(rows)


def make_pareto(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    xs = [r["size_kb"] for r in rows]
    ys = [r["accuracy_pct"] for r in rows]
    lats = [r["mean_latency_us"] for r in rows]
    names = [r["variant"] for r in rows]

    ax.scatter(xs, ys, s=[max(l * 60, 120) for l in lats],
               c=range(len(rows)), cmap="viridis", edgecolors="k", zorder=3)
    # De-collide labels: variants that share (size, accuracy) get stacked offsets.
    seen = {}
    for x, y, n, l in zip(xs, ys, names, lats):
        key = (round(x, 2), round(y, 2))
        k = seen.get(key, 0)
        seen[key] = k + 1
        dy = 10 + k * 24                       # stack repeats upward
        ax.annotate(f"{n}\n{l:.1f} us", (x, y),
                    textcoords="offset points", xytext=(10, dy), fontsize=9,
                    arrowprops=dict(arrowstyle="-", color="grey", lw=0.6))

    # Pareto frontier: minimise size, maximise accuracy
    order = sorted(range(len(rows)), key=lambda i: xs[i])
    frontier_x, frontier_y, best = [], [], -1
    for i in order:
        if ys[i] > best:
            best = ys[i]
            frontier_x.append(xs[i])
            frontier_y.append(ys[i])
    ax.plot(frontier_x, frontier_y, "r--", lw=1.5, label="Pareto frontier", zorder=2)

    ax.set_xlabel("Model size (KB)  — lower is better")
    ax.set_ylabel("Validation accuracy (%)  — higher is better")
    ax.set_title("LogiEdge model variants — Pareto (bubble size = latency)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(RESULTS, "pareto_chart.png")
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
