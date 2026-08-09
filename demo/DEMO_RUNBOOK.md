# LogiEdge — Demo Video Runbook (15–20 min)

This is the shot list for Deliverable 2. **You** record and narrate it live — the
video is the integrity mechanism, so explain what you built as you go. Times are
guidance.

## 0. Setup (before recording)
- `mosquitto -c mosquitto.conf` running in a terminal.
- venv activated; models already built (or build them on camera in §3).
- Split terminal into 3–4 panes.

## 1. Problem & architecture (2 min)
- Open `scenario_architecture/system_architecture.png`; walk the offline-first
  loop: sensors → local MQTT → preprocess → infer → alert log; uplink only syncs.
- State the three classes and the 90 s SLA / connectivity constraint.

## 2. Sensor simulator + MQTT (2 min)
- Run `simulator.py --anomaly none`; in another pane `mosquitto_sub -t 'logibridge/#' -v`
  to show live temperature/vibration/door messages flowing over MQTT.
- Ctrl-C, rerun with `--anomaly combined`; point out temperature drifting and
  vibration stepping up.

## 3. Training + accuracy gate (2 min)
- `python training/generate_dataset.py` — show the class window counts.
- `python training/train_model.py` — show **validation accuracy > 88 %** and the
  PASS line. Explain the 32→16→3 MLP and label smoothing.

## 4. Conversion + 3 variants (2 min)
- `python training/convert_ptq.py` and `prune_quantise.py`.
- Show the three `.tflite` sizes; note INT8 and 35 % structured pruning.

## 5. Live inference over MQTT (3 min)  ← core demo
- Pane A: `simulator.py --anomaly none` → Pane B: `inference_service.py` →
  show a run of **[Normal]** classifications, **no alerts** written.
- Restart Pane A with `--anomaly combined` → show **[Critical] <-- ALERT** and
  `tail -f` the local `alerts.jsonl` filling up. This proves the offline loop.

## 6. Docker + OTA layer-cache (2 min)
- `docker build -t logibridge-inference:latest inference/` (first build).
- Change ONLY `inference/model.tflite` (swap M2→M3), rebuild, and show Docker
  **reuses cached layers** and rebuilds only the model layer.
- State the bandwidth saving for 85 trucks (see `deployment/ota_strategy.md`).

## 7. PSI drift monitoring (2 min)  ← core demo
- Run `drift_monitor.py`; start with clean data → **PSI < 0.10 (stable)**.
- Switch simulator to `--anomaly combined` → within ~5 min
  **[LOGIBRIDGE DRIFT ALERT] PSI=…** (> 0.25).
- Restore clean data → **PSI back < 0.10 (recovered)**.
  (Offline dry-run numbers: clean 0.086 → drift 1.41 → recover 0.02.)

## 8. Ansible idempotency (1 min)
- `ansible-playbook -i 'localhost,' -c local deployment/logibridge_deploy.yml`
  twice. Show the **second run reports `changed=0`**.

## 9. Optimisation & Pareto (1 min)
- Open `optimisation/results/pareto_chart.png` and `benchmark_results.csv`.
- State the deployment recommendation and Class-2 recall.

## 10. Wrap (1 min)
- One genuine difficulty you hit, one architectural change you'd make.

> Tip: test the uploaded link from an incognito window before submitting.
