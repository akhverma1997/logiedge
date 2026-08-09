"""
Generates system_architecture.png (Component A, Task A2).

Shows: truck edge node, sensor connections, local MQTT broker, inference
pipeline, local alert log, cellular uplink, operations centre backend, and the
offline-first sync path. Clarity over format.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(__file__)


def box(ax, x, y, w, h, text, fc="#EAF4FB", ec="#1C7293", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.4, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, color="#065A82", style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=14, linewidth=1.4,
                                 color=color, linestyle=ls))


fig, ax = plt.subplots(figsize=(12, 7))
ax.set_xlim(0, 12)
ax.set_ylim(0, 7)
ax.axis("off")

# --- truck edge node boundary ---------------------------------------------
ax.add_patch(FancyBboxPatch((0.2, 0.4), 7.6, 6.2, boxstyle="round,pad=0.02,rounding_size=0.1",
                            linewidth=2, edgecolor="#065A82", facecolor="#F7FBFE"))
ax.text(4.0, 6.3, "ON-TRUCK EDGE NODE  (Raspberry Pi 5 + AI HAT+, offline-capable)",
        ha="center", fontsize=11, fontweight="bold", color="#065A82")

# sensors
box(ax, 0.5, 5.0, 1.7, 0.7, "Temp sensor\n1 Hz", fc="#FFF")
box(ax, 0.5, 4.1, 1.7, 0.7, "Vibration\n500 Hz x3", fc="#FFF")
box(ax, 0.5, 3.2, 1.7, 0.7, "Door\nevents", fc="#FFF")

# broker
box(ax, 3.0, 4.1, 1.8, 1.5, "Local MQTT\nBroker\n(Mosquitto)", fc="#D6EAF8", bold=True)

# inference pipeline
box(ax, 5.4, 4.6, 2.1, 1.0, "Preprocessing\n5-sample MA -> 30s/10s\nwindow -> 6 features", fc="#EAF4FB")
box(ax, 5.4, 3.3, 2.1, 1.0, "TFLite Inference\n(INT8 MLP)\nNormal/Warning/Critical", fc="#D5F5E3", bold=True)

# alert log + drift
box(ax, 3.0, 2.0, 1.8, 0.9, "Local Alert Log\n(alerts.jsonl)\noffline-first", fc="#FDEBD0", bold=True)
box(ax, 5.4, 2.0, 2.1, 0.9, "PSI Drift Monitor\n(rolling 100)", fc="#FADBD8")

# cellular uplink
box(ax, 3.0, 0.6, 1.8, 0.8, "Cellular Uplink\n(M2M SIM)", fc="#FCF3CF")

# --- ops centre ------------------------------------------------------------
box(ax, 8.6, 2.6, 3.0, 1.8, "OPERATIONS CENTRE\nBACKEND\n\nAlert dashboard,\nchain-of-custody store,\nOTA model registry",
    fc="#E8DAEF", ec="#6C3483", fs=9, bold=True)

# --- arrows ----------------------------------------------------------------
for sy in (5.35, 4.45, 3.55):
    arrow(ax, 2.2, sy, 3.0, 4.85)                 # sensors -> broker
arrow(ax, 4.8, 4.9, 5.4, 5.1)                     # broker -> preprocessing
arrow(ax, 6.45, 4.6, 6.45, 4.3)                   # preprocess -> inference
arrow(ax, 5.4, 3.7, 4.8, 4.6, color="#1C7293")    # inference result -> broker (publish)
arrow(ax, 5.4, 3.5, 4.8, 2.5)                     # inference -> alert log
arrow(ax, 5.4, 2.6, 4.8, 2.5, color="#C0392B")    # broker/inference -> drift
arrow(ax, 3.9, 2.0, 3.9, 1.4)                     # alert log -> uplink
arrow(ax, 4.8, 1.0, 8.6, 2.9, ls="--")            # uplink -> ops centre (sync when online)
ax.text(6.7, 1.3, "sync alert log\nwhen coverage returns", fontsize=8,
        color="#7B7D7D", ha="center", style="italic")
arrow(ax, 8.6, 3.5, 4.8, 0.9, color="#6C3483", ls="--", style="-|>")  # OTA down
ax.text(7.0, 1.75, "OTA model push (canary)", fontsize=8, color="#6C3483", ha="center", style="italic")

ax.text(4.0, 0.15, "Real-time loop (sensors -> broker -> preprocess -> infer -> alert log) runs FULLY OFFLINE; "
        "uplink is used only opportunistically.", ha="center", fontsize=8.5, color="#444")

fig.tight_layout()
out = os.path.join(HERE, "system_architecture.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print("wrote", out)
