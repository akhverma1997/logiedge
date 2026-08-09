"""
LogiEdge — Cold-Chain Truck Sensor Simulator (Component C, Task C1)

Generates three realistic sensor streams for a refrigerated truck and publishes
them to a local Mosquitto broker:

    temperature    1   Hz    N(4.0 C, 0.3)      setpoint 4 C
    vibration_rms  0.5 Hz    N(0.45 g, 0.05)    compressor RMS
    door_event     event     OPEN / CLOSE with timestamp

Anomaly modes (--anomaly):
    none        all streams nominal
    temp_drift  temperature drifts +0.08 C per reading (linear) -> Warning
    vibration   vibration steps to N(1.2 g, 0.15) -> bearing wear
    combined    both temp_drift and vibration together -> Critical

MQTT topics (published to broker on --host/--port):
    logibridge/trucks/<truck_id>/temperature
    logibridge/trucks/<truck_id>/vibration
    logibridge/trucks/<truck_id>/door

Each message is JSON: {"truck_id", "ts", "value"/"state", "stream", "anomaly"}.

Usage:
    python simulator.py --anomaly none --duration 60
    python simulator.py --anomaly temp_drift --truck-id TRK-01
"""
import argparse
import json
import time
import random
import numpy as np
import paho.mqtt.client as mqtt

# --- stream constants (from the problem statement) --------------------------
TEMP_HZ = 1.0            # 1 sample / second
VIB_HZ = 0.5             # 1 sample / 2 seconds
TEMP_SETPOINT = 4.0
TEMP_MEAN, TEMP_STD = 4.0, 0.3
VIB_MEAN, VIB_STD = 0.45, 0.05
VIB_ANOM_MEAN, VIB_ANOM_STD = 1.2, 0.15
TEMP_DRIFT_PER_READING = 0.08          # C added each temperature reading (spec)
TEMP_AMBIENT_CEILING = 32.0            # physical cap: cargo can't exceed cabin
                                       # ambient; drift saturates here instead of
                                       # running away to absurd values
DOOR_OPEN_PROB_PER_SEC = 0.01          # roughly one door event every ~100 s

TOPIC_FMT = "logibridge/trucks/{truck_id}/{stream}"


def build_arg_parser():
    p = argparse.ArgumentParser(description="LogiEdge cold-chain sensor simulator")
    p.add_argument("--anomaly", choices=["none", "temp_drift", "vibration", "combined"],
                   default="none", help="anomaly injection mode")
    p.add_argument("--truck-id", default="TRK-01", help="truck identifier")
    p.add_argument("--host", default="localhost", help="MQTT broker host")
    p.add_argument("--port", type=int, default=1883, help="MQTT broker port")
    p.add_argument("--duration", type=float, default=0.0,
                   help="seconds to run (0 = run until Ctrl-C)")
    p.add_argument("--seed", type=int, default=None, help="RNG seed for reproducibility")
    p.add_argument("--quiet", action="store_true", help="suppress per-message stdout")
    return p


def make_client(host, port):
    # paho-mqtt 2.x requires the callback API version argument
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:                        # paho-mqtt 1.x fallback
        client = mqtt.Client()
    client.connect(host, port, keepalive=60)
    client.loop_start()
    return client


def publish(client, truck_id, stream, payload, quiet):
    topic = TOPIC_FMT.format(truck_id=truck_id, stream=stream)
    client.publish(topic, json.dumps(payload), qos=1)
    if not quiet:
        print(f"{topic}  {payload}")


def run(args):
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    client = make_client(args.host, args.port)

    temp_anom = args.anomaly in ("temp_drift", "combined")
    vib_anom = args.anomaly in ("vibration", "combined")

    start = time.time()
    tick = 0                       # 1-second ticks
    drift_accum = 0.0              # accumulated temperature drift
    door_state = "CLOSE"

    print(f"[simulator] truck={args.truck_id} anomaly={args.anomaly} "
          f"broker={args.host}:{args.port} duration={args.duration or 'inf'}s")
    try:
        while True:
            now = time.time()
            ts = round(now, 3)

            # --- temperature: 1 Hz -----------------------------------------
            if temp_anom:
                drift_accum += TEMP_DRIFT_PER_READING
            temp = float(np.random.normal(TEMP_MEAN, TEMP_STD) + drift_accum)
            temp = min(temp, TEMP_AMBIENT_CEILING)     # saturate at ambient
            publish(client, args.truck_id, "temperature",
                    {"truck_id": args.truck_id, "ts": ts, "value": round(temp, 4),
                     "stream": "temperature", "anomaly": args.anomaly}, args.quiet)

            # --- vibration: 0.5 Hz (every other tick) ----------------------
            if tick % 2 == 0:
                if vib_anom:
                    vib = float(np.random.normal(VIB_ANOM_MEAN, VIB_ANOM_STD))
                else:
                    vib = float(np.random.normal(VIB_MEAN, VIB_STD))
                vib = max(vib, 0.0)
                publish(client, args.truck_id, "vibration",
                        {"truck_id": args.truck_id, "ts": ts, "value": round(vib, 4),
                         "stream": "vibration_rms", "anomaly": args.anomaly}, args.quiet)

            # --- door: discrete stochastic event ---------------------------
            if random.random() < DOOR_OPEN_PROB_PER_SEC:
                door_state = "OPEN" if door_state == "CLOSE" else "CLOSE"
                publish(client, args.truck_id, "door",
                        {"truck_id": args.truck_id, "ts": ts, "state": door_state,
                         "stream": "door_event", "anomaly": args.anomaly}, args.quiet)

            tick += 1
            if args.duration and (now - start) >= args.duration:
                break
            # sleep to the next 1-second boundary
            time.sleep(max(0.0, (start + tick / TEMP_HZ) - time.time()))
    except KeyboardInterrupt:
        print("\n[simulator] stopped by user")
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    run(build_arg_parser().parse_args())
