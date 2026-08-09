"""
LogiEdge — Mandatory Normalisation Experiment (Component C, Task C2)

Runs inference on the held-out validation set with (a) the correct frozen
normalisation stats and (b) stats shifted by +3 sigma, and reports the accuracy
change. This demonstrates WHY normalisation stats must be frozen and correct:
a drift in the stats (equivalent to recomputing them from contaminated live
data) degrades the classifier.

Result is printed and written to reports/normalisation_experiment.txt.
"""
import os
import sys
import numpy as np

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import normalise, load_stats

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")


def run_acc(interp, inp, out, Xn, yv):
    preds = []
    for i in range(len(Xn)):
        x = Xn[i:i + 1].astype(np.float32)
        if inp["dtype"] == np.int8:
            s, z = inp["quantization"]
            x = np.round(x / s + z).astype(np.int8)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        preds.append(int(np.argmax(interp.get_tensor(out["index"])[0])))
    return 100.0 * np.mean(np.array(preds) == yv)


def main():
    Xraw = np.load(os.path.join(ROOT, "training", "X_raw.npy"))
    y = np.load(os.path.join(ROOT, "training", "y.npy"))
    _, Xr_val, _, yv = train_test_split(Xraw, y, test_size=0.20,
                                        stratify=y, random_state=42)
    stats = load_stats(os.path.join(HERE, "training_stats.npy"))

    interp = tf.lite.Interpreter(
        model_path=os.path.join(ROOT, "training", "models", "m2_int8.tflite"))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    correct = run_acc(interp, inp, out, normalise(Xr_val, stats), yv)
    shifted = stats.copy()
    shifted[0] = shifted[0] + 3 * shifted[1]           # shift means by +3 sigma
    shifted_acc = run_acc(interp, inp, out, normalise(Xr_val, shifted), yv)

    lines = [
        "Normalisation experiment (Task C2)",
        f"  correct stats          : {correct:.2f}% accuracy",
        f"  stats shifted +3 sigma : {shifted_acc:.2f}% accuracy",
        f"  degradation            : {correct - shifted_acc:.2f} percentage points",
        "",
        "Conclusion: freezing correct normalisation stats is a safety requirement.",
        "Shifted/contaminated stats (e.g. recomputed from drifting live data)",
        "measurably degrade classification of cold-chain violations.",
    ]
    print("\n".join(lines))
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "normalisation_experiment.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
