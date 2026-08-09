"""
LogiEdge — Model Training (Component D, Task D1)

Trains the FP32 baseline classifier (variant M1):
    Input:  6 normalised features
    MLP:    Dense(32, relu) -> Dense(16, relu) -> Dense(3, softmax)
    Split:  80/20 stratified train/val
    Gate:   validation accuracy MUST exceed 88% (hard requirement)

Saves:
    training/models/m1_fp32.keras      Keras model (baseline for all variants)
    training/models/val_X.npy          held-out validation features
    training/models/val_y.npy          held-out validation labels
    training/models/train_X.npy        training features (calibration source)

Run generate_dataset.py first to produce X.npy / y.npy.
"""
import os
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")   # Keras 2 -> reliable TFLite convert
import tensorflow as tf
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(__file__)
MODELS = os.path.join(HERE, "models")
ACC_GATE = 0.88
SEED = 42


def build_model():
    tf.random.set_seed(SEED)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(6,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax"),
    ])
    # Label smoothing (0.1) deliberately caps the softmax so the model does NOT
    # saturate to 1.000 confidence. That keeps the confidence score genuinely
    # informative — it drops on ambiguous/drifted windows — which is what makes
    # the confidence-distribution PSI drift monitor (Task E1) able to react.
    # It also yields a better-calibrated safety monitor.
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                  metrics=["accuracy"])
    return model


def main():
    os.makedirs(MODELS, exist_ok=True)
    X = np.load(os.path.join(HERE, "X.npy"))
    y = np.load(os.path.join(HERE, "y.npy"))

    Xtr, Xval, ytr, yval = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    print(f"train={Xtr.shape} val={Xval.shape} "
          f"(val class counts {np.bincount(yval).tolist()})")

    # one-hot for CategoricalCrossentropy(label_smoothing)
    ytr_oh = tf.keras.utils.to_categorical(ytr, num_classes=3)
    yval_oh = tf.keras.utils.to_categorical(yval, num_classes=3)

    model = build_model()
    model.summary()
    model.fit(Xtr, ytr_oh, validation_data=(Xval, yval_oh),
              epochs=120, batch_size=16, verbose=2)

    val_loss, val_acc = model.evaluate(Xval, yval_oh, verbose=0)
    print(f"\nValidation accuracy: {val_acc*100:.2f}%  (gate = {ACC_GATE*100:.0f}%)")

    model.save(os.path.join(MODELS, "m1_fp32.keras"))
    np.save(os.path.join(MODELS, "val_X.npy"), Xval)
    np.save(os.path.join(MODELS, "val_y.npy"), yval)
    np.save(os.path.join(MODELS, "train_X.npy"), Xtr)

    if val_acc <= ACC_GATE:
        raise SystemExit(
            f"FAIL: validation accuracy {val_acc*100:.2f}% does not exceed "
            f"{ACC_GATE*100:.0f}%. Revisit feature extraction / architecture "
            f"before proceeding (per Task D1).")
    print("PASS: model meets the pharmaceutical cold-chain accuracy gate.")


if __name__ == "__main__":
    main()
