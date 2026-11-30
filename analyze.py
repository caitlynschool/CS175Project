"""Compare fixed timer, delay-only PPO, and fairness PPO from SUMO tripinfo files.

Run from the repo root after training + the fixed-timer evaluation:
    python analyze.py

Writes outputs/summary_rush.csv and outputs/comparison_rush.png.
Minor road = vehicles whose id starts with f_ns or f_sn (see make_routes.py).
"""
import glob
import os
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

CONTROLLERS = {
    "fixed timer": "outputs/eval_fixed_rush/tripinfo_ep*.xml",
    "delay-only PPO": "outputs/delay_rush/seed*/tripinfo_ep*.xml",
    "fairness PPO": "outputs/fair_rush/seed*/tripinfo_ep*.xml",
}
MINOR = ("f_ns", "f_sn")


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def summarize(path):
    trips = ET.parse(path).getroot().findall("tripinfo")
    minor = [t for t in trips if t.get("id").startswith(MINOR)]
    major = [t for t in trips if not t.get("id").startswith(MINOR)]
    get = lambda ts, k: [float(t.get(k)) for t in ts]
    return {
        "finished": len(trips),
        "avg_time_loss": mean(get(trips, "timeLoss")),
        "major_avg_wait": mean(get(major, "waitingTime")),
        "minor_avg_wait": mean(get(minor, "waitingTime")),
        "minor_max_wait": max(get(minor, "waitingTime")) if minor else float("nan"),
    }


rows = []
for name, pattern in CONTROLLERS.items():
    for path in sorted(glob.glob(pattern)):
        parent = os.path.basename(os.path.dirname(path))      # "seed0", or "eval_fixed_rush"
        run = parent if parent.startswith("seed") else "fixed"
        rows.append({"controller": name, "run": run, "file": os.path.basename(path),
                     **summarize(path)})

if not rows:
    raise SystemExit("No tripinfo files found. Check the paths in CONTROLLERS.")

episodes = pd.DataFrame(rows)
metrics = ["finished", "avg_time_loss", "major_avg_wait", "minor_avg_wait", "minor_max_wait"]

# One row per (controller, training seed): average over its evaluation episodes.
runs = episodes.groupby(["controller", "run"], as_index=False)[metrics].mean()

order = [c for c in CONTROLLERS if c in set(runs["controller"])]
summary = runs.groupby("controller")[metrics].agg(["mean", "std"]).reindex(order).round(1)
print(summary.to_string())
summary.to_csv("outputs/summary_rush.csv")

# ---- plots: bars = mean over runs, dots = individual training seeds ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, metric, title in [(axes[0], "avg_time_loss", "Average delay per vehicle (s)"),
                          (axes[1], "minor_max_wait", "Minor-road max wait (s)")]:
    means = [runs[runs.controller == c][metric].mean() for c in order]
    ax.bar(range(len(order)), means, alpha=0.5)
    for i, c in enumerate(order):
        ys = runs[runs.controller == c][metric]
        ax.scatter([i] * len(ys), ys, color="black", zorder=3, s=18)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=15)
    ax.set_title(title)

ax = axes[2]
for c in order:
    d = runs[runs.controller == c]
    ax.scatter(d["avg_time_loss"], d["minor_max_wait"], label=c, s=50)
ax.set_xlabel("average delay per vehicle (s)")
ax.set_ylabel("minor-road max wait (s)")
ax.set_title("Trade-off (one dot per training seed)")
ax.legend()

plt.tight_layout()
plt.savefig("outputs/comparison_rush.png", dpi=150)
print("Saved outputs/summary_rush.csv and outputs/comparison_rush.png")