"""
LogiEdge — TFLite Conversion (Component D + Component F, variants M1 & M2)

Produces two TFLite artefacts from the trained FP32 Keras model:

    M1  m1_fp32.tflite   float32 TFLite (no quantisation) — baseline on device
    M2  m2_int8.tflite   FULL INT8 post-training quantisation (PTQ)

M2 uses tf.lite.TFLiteConverter with DEFAULT optimisation + a representative
dataset drawn from >=200 real training samples, and forces int8 input/output so
the whole graph is integer (deployable on the INT8-only paths of the target MCU).

Run train_model.py first.
"""
import os
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")   # Keras 2 -> reliable TFLite convert
import tensorflow as tf

HERE = os.path.dirname(__file__)
MODELS = os.path.join(HERE, "models")
N_CALIB = 200                       # >= 200 calibration samples (spec)


def representative_dataset():
    Xtr = np.load(os.path.join(MODELS, "train_X.npy")).astype(np.float32)
    idx = np.random.default_rng(0).choice(len(Xtr), size=min(N_CALIB, len(Xtr)),
                                           replace=False)
    for i in idx:
        yield [Xtr[i:i + 1]]


def convert_fp32(model):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    return conv.convert()


def convert_int8(model):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative_dataset
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def main():
    model = tf.keras.models.load_model(os.path.join(MODELS, "m1_fp32.keras"))

    fp32 = convert_fp32(model)
    with open(os.path.join(MODELS, "m1_fp32.tflite"), "wb") as f:
        f.write(fp32)
    print(f"m1_fp32.tflite : {len(fp32)/1024:.1f} KB")

    int8 = convert_int8(model)
    with open(os.path.join(MODELS, "m2_int8.tflite"), "wb") as f:
        f.write(int8)
    print(f"m2_int8.tflite : {len(int8)/1024:.1f} KB "
          f"({len(fp32)/len(int8):.1f}x smaller than FP32)")


if __name__ == "__main__":
    main()
