"""
LogiEdge — Edge Inference Service (Component D, Task D2)

Runs inside the on-truck Docker container. It:

  1. Subscribes to the local MQTT broker for temperature / vibration / door.
  2. Maintains a rolling buffer and, every STEP_SEC, forms a 30 s window.
  3. Preprocesses (moving average -> 6 features -> normalise with FROZEN stats).
  4. Runs the TFLite model (FP32 or INT8, selected by MODEL_PATH).
  5. Publishes the result to  logibridge/trucks/<truck_id>/inference.
  6. Appends every Warning/Critical to a LOCAL alert log (offline-first). The
     log is drained to the ops centre when connectivity returns (sync stub).

Configuration is by environment variable so model variants swap without rebuild:
    MODEL_PATH   path to the .tflite (default /opt/logibridge/model.tflite)
    STATS_PATH   path to training_stats.npy
    TRUCK_ID     truck identifier (default TRK-01)
    MQTT_HOST / MQTT_PORT
    ALERT_LOG    local alert-log path (default /opt/logibridge/alerts.jsonl)
"""
import os
import sys
import json
import time
import threading
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data_pipeline"))
sys.path.insert(0, "/app/data_pipeline")           # in-container path
try:
    from preprocessing import (extract_features, moving_average, load_stats,
                               normalise, WINDOW_SEC, STEP_SEC, MA_SAMPLES)
except ImportError:                                # fall back to vendored copy
    from preprocessing import *  # noqa

import paho.mqtt.client as mqtt

try:
    import tflite_runtime.interpreter as tflite    # slim runtime if present
    Interpreter = tflite.Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

MODEL_PATH = os.environ.get("MODEL_PATH", "/opt/logibridge/model.tflite")
STATS_PATH = os.environ.get("STATS_PATH", "/opt/logibridge/training_stats.npy")
TRUCK_ID = os.environ.get("TRUCK_ID", "TRK-01")
MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
ALERT_LOG = os.environ.get("ALERT_LOG", "/opt/logibridge/alerts.jsonl")

LABELS = {0: "Normal", 1: "Warning", 2: "Critical"}


class Inferencer:
    def __init__(self):
        self.interp = Interpreter(model_path=MODEL_PATH)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.int8 = self.inp["dtype"] == np.int8
        self.stats = load_stats(STATS_PATH)

    def predict(self, feat6):
        x = normalise(feat6.reshape(1, -1), self.stats).astype(np.float32)
        if self.int8:
            s, z = self.inp["quantization"]
            x = np.round(x / s + z).astype(np.int8)
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        y = self.interp.get_tensor(self.out["index"])[0].astype(np.float32)
        if self.out["dtype"] == np.int8:
            s, z = self.out["quantization"]
            y = (y - z) * s
        probs = y / max(y.sum(), 1e-9)
        cls = int(np.argmax(probs))
        return cls, float(probs[cls]), probs.tolist()


class Buffers:
    def __init__(self):
        self.temp = []          # (ts, value)
        self.vib = []
        self.lock = threading.Lock()

    def add(self, stream, ts, value):
        with self.lock:
            if stream == "temperature":
                self.temp.append((ts, value))
            elif stream == "vibration":
                self.vib.append((ts, value))
            # prune to last 2 windows
            cutoff = time.time() - 2 * WINDOW_SEC
            self.temp = [(t, v) for t, v in self.temp if t >= cutoff]
            self.vib = [(t, v) for t, v in self.vib if t >= cutoff]

    def window(self):
        with self.lock:
            now = time.time()
            w0 = now - WINDOW_SEC
            t = [(ts, v) for ts, v in self.temp if ts >= w0]
            v = [(ts, v) for ts, v in self.vib if ts >= w0]
        return t, v


def features_from_window(t, v):
    if len(t) < 2:
        return None
    t_ts = np.array([x for x, _ in t])
    t_v = moving_average(np.array([x for _, x in t]))
    v_v = moving_average(np.array([x for _, x in v])) if v else np.array([])
    return extract_features(t_v, t_ts, v_v)


def append_alert(record):
    os.makedirs(os.path.dirname(ALERT_LOG) or ".", exist_ok=True)
    with open(ALERT_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")


def main():
    buf = Buffers()
    inf = Inferencer()
    print(f"[inference] model={MODEL_PATH} int8={inf.int8} truck={TRUCK_ID} "
          f"broker={MQTT_HOST}:{MQTT_PORT}")

    def on_message(client, userdata, msg):
        try:
            p = json.loads(msg.payload)
        except Exception:
            return
        if msg.topic.endswith("/temperature"):
            buf.add("temperature", p["ts"], p["value"])
        elif msg.topic.endswith("/vibration"):
            buf.add("vibration", p["ts"], p["value"])

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:
        client = mqtt.Client()
    client.on_message = on_message
    client.connect(MQTT_HOST, MQTT_PORT, 60)
    client.subscribe(f"logibridge/trucks/{TRUCK_ID}/temperature", qos=1)
    client.subscribe(f"logibridge/trucks/{TRUCK_ID}/vibration", qos=1)
    client.loop_start()

    topic = f"logibridge/trucks/{TRUCK_ID}/inference"
    try:
        while True:
            time.sleep(STEP_SEC)
            feat = features_from_window(*buf.window())
            if feat is None:
                continue
            cls, conf, probs = inf.predict(feat)
            result = {"truck_id": TRUCK_ID, "ts": round(time.time(), 3),
                      "class": cls, "label": LABELS[cls],
                      "confidence": round(conf, 4), "probs": probs}
            client.publish(topic, json.dumps(result), qos=1)
            flag = "" if cls == 0 else "  <-- ALERT"
            print(f"[{result['label']:8}] conf={conf:.3f} probs="
                  f"{[round(x,3) for x in probs]}{flag}")
            if cls != 0:                     # offline-first local alert log
                append_alert(result)
    except KeyboardInterrupt:
        print("\n[inference] stopped")
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
