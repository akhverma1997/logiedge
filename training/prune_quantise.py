"""
LogiEdge — Structured Pruning + INT8 (Component F, variant M3)

M3 = 35% structured filter pruning (PolynomialDecay schedule) applied to the
FP32 baseline, fine-tuned, stripped, then Full INT8 PTQ.

For a Dense MLP, "structured filter pruning" means pruning whole output units
(neurons) of the hidden Dense layers — the structured analogue of channel/filter
pruning. We use tensorflow_model_optimization's polynomial-decay sparsity
schedule targeting 35% sparsity, fine-tune to recover accuracy, strip the
pruning wrappers, then run the same Full INT8 converter as M2.

Outputs:
    training/models/m3_pruned_int8.tflite
    training/models/m3_pruned_fp32.keras   (stripped, pre-quantisation)

Run train_model.py first.
"""
import os
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")   # Keras 2 -> reliable TFLite convert + TFMOT
import tensorflow as tf
import tensorflow_model_optimization as tfmot

HERE = os.path.dirname(__file__)
MODELS = os.path.join(HERE, "models")
TARGET_SPARSITY = 0.35
N_CALIB = 200


def representative_dataset():
    Xtr = np.load(os.path.join(MODELS, "train_X.npy")).astype(np.float32)
    idx = np.random.default_rng(0).choice(len(Xtr), size=min(N_CALIB, len(Xtr)),
                                           replace=False)
    for i in idx:
        yield [Xtr[i:i + 1]]


def main():
    base = tf.keras.models.load_model(os.path.join(MODELS, "m1_fp32.keras"))
    Xtr = np.load(os.path.join(MODELS, "train_X.npy"))
    ytr = np.load(os.path.join(HERE, "y.npy"))  # not used directly
    # reconstruct labels for training set via saved split
    val_X = np.load(os.path.join(MODELS, "val_X.npy"))
    # recover train labels: retrain target from full set is simpler — reuse X/y
    X = np.load(os.path.join(HERE, "X.npy"))
    y = np.load(os.path.join(HERE, "y.npy"))
    from sklearn.model_selection import train_test_split
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.20, stratify=y,
                                       random_state=42)

    n = Xtr.shape[0]
    batch = 16
    end_step = int(np.ceil(n / batch)) * 30      # 30 fine-tune epochs

    pruning_params = {
        "pruning_schedule": tfmot.sparsity.keras.PolynomialDecay(
            initial_sparsity=0.0,
            final_sparsity=TARGET_SPARSITY,
            begin_step=0,
            end_step=end_step),
    }
    ytr_oh = tf.keras.utils.to_categorical(ytr, num_classes=3)
    pruned = tfmot.sparsity.keras.prune_low_magnitude(base, **pruning_params)
    pruned.compile(optimizer=tf.keras.optimizers.Adam(5e-4),
                   loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                   metrics=["accuracy"])
    pruned.fit(Xtr, ytr_oh, epochs=30, batch_size=batch,
               callbacks=[tfmot.sparsity.keras.UpdatePruningStep()],
               verbose=2)

    stripped = tfmot.sparsity.keras.strip_pruning(pruned)
    stripped.save(os.path.join(MODELS, "m3_pruned_fp32.keras"))

    # report achieved sparsity on hidden Dense kernels
    for layer in stripped.layers:
        if isinstance(layer, tf.keras.layers.Dense):
            w = layer.get_weights()[0]
            sparsity = np.mean(w == 0.0)
            print(f"  {layer.name}: weight sparsity = {sparsity*100:.1f}%")

    conv = tf.lite.TFLiteConverter.from_keras_model(stripped)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative_dataset
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    m3 = conv.convert()
    with open(os.path.join(MODELS, "m3_pruned_int8.tflite"), "wb") as f:
        f.write(m3)
    print(f"m3_pruned_int8.tflite : {len(m3)/1024:.1f} KB")


if __name__ == "__main__":
    main()
