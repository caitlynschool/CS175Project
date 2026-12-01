"""Trade-off curve across fairness weights (lambda), rush demand.

Run from the repo root after the lambda sweep:
    python analyze_sweep.py

Writes outputs/summary_sweep_rush.csv and outputs/tradeoff_rush.png.
Delay-only PPO is plotted as lambda = 0 (the fairness reward with lambda 0 is the delay reward).
"""
import glob
import os
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# (label, lambda or None, tripinfo pattern)
CONTROLLERS = [
    ("fixed timer", None, "outputs/eval_fixed_rush/tripinfo_ep*.xml"),
    ("delay-only (lam 0)", 0.0, "outputs/delay_rush/seed*/tripinfo_ep*.xml"),
    ("fair lam 0.1", 0.1, "outputs/fair_lam0.1_rush/seed*/tripinfo_ep*.xml"),
    ("fair lam 0.3", 0.3, "outputs/fair_lam0.3_rush/seed*/tripinfo_ep*.xml"),
    ("fair lam 1.0", 1.0, "outputs/fair_rush/seed*/tripinfo_ep*.xml"),
    ("fair lam 3.0", 3.0, "outputs/fair_lam3.0_rush/seed*/tripinfo_ep*.xml"),
    ("shared delay (1 light)", None, "outputs/shared_delay_rush/seed*/tripinfo_ep*.xml"),
    ("shared fair lam 1.0 (1 light)", None, "outputs/shared_fair_rush/seed*/tripinfo_ep*.xml"),
]
MINOR = ("f_ns", "f_sn")
METRICS = ["finished", "avg_time_loss", "major_avg_wait", "minor_avg_wait", "minor_max_wait"]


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
for label, lam, pattern in CONTROLLERS:
    for path in sorted(glob.glob(pattern)):
        parent = os.path.basename(os.path.dirname(path))
        run = parent if parent.startswith("seed") else "fixed"
        rows.append({"controller": label, "run": run, **summarize(path)})

if not rows:
    raise SystemExit("No tripinfo files found. Check the paths in CONTROLLERS.")

episodes = pd.DataFrame(rows)
# average the evaluation episodes within each training seed first
runs = episodes.groupby(["controller", "run"], as_index=False)[METRICS].mean()

lam_of = {label: lam for label, lam, _ in CONTROLLERS}
order = [label for label, _, _ in CONTROLLERS if label in set(runs["controller"])]
n_runs = runs.groupby("controller").size().reindex(order)
mean_df = runs.groupby("controller")[METRICS].mean().reindex(order)
std_df = runs.groupby("controller")[METRICS].std().reindex(order)

table = mean_df.round(1).join(std_df.round(1), rsuffix="_std")
table.insert(0, "n_seeds", n_runs)
print(table.to_string())
table.to_csv("outputs/summary_sweep_rush.csv")

# ---- trade-off curve: x = average delay, y = worst minor-road wait ----
curve = [c for c in order if lam_of[c] is not None]
x = [mean_df.loc[c, "avg_time_loss"] for c in curve]
y = [mean_df.loc[c, "minor_max_wait"] for c in curve]
xerr = [std_df.loc[c, "avg_time_loss"] for c in curve]
yerr = [std_df.loc[c, "minor_max_wait"] for c in curve]

fig, ax = plt.subplots(figsize=(7, 5))
ax.errorbar(x, y, xerr=xerr, yerr=yerr, marker="o", capsize=3)
for c, xi, yi in zip(curve, x, y):
    ax.annotate(f"lam={lam_of[c]}", (xi, yi), textcoords="offset points", xytext=(7, 7))
ax.set_xlabel("average delay per vehicle (s)  [lower is better]")
ax.set_ylabel("minor-road max wait (s)  [lower is better]")
ax.set_title("Delay vs. minor-road fairness (bars = std across training seeds)")

if "fixed timer" in order:
    ft = mean_df.loc["fixed timer"]
    ax.text(0.98, 0.98,
            f"fixed timer (off chart): delay {ft['avg_time_loss']:.0f} s, "
            f"minor max wait {ft['minor_max_wait']:.0f} s",
            transform=ax.transAxes, ha="right", va="top", fontsize=8)

plt.tight_layout()
plt.savefig("outputs/tradeoff_rush.png", dpi=150)
print("Saved outputs/summary_sweep_rush.csv and outputs/tradeoff_rush.png")