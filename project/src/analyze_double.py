"""Compare controllers on the double intersection from SUMO tripinfo files.

    python analyze_double.py

Writes outputs/summary_double.csv. Side roads = vehicles entering from C, D, G, H.
Skips any controller whose files don't exist yet.
"""
import glob
import os
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
import pandas as pd

CONTROLLERS = {
    "fixed timer": "outputs/eval_fixed_double_rush/tripinfo_ep*.xml",
    "fixed timer (half demand)": "outputs/eval_fixed_double_half/tripinfo_ep*.xml",
    "shared PPO (delay)": "outputs/shared_delay_double/seed*/tripinfo_ep*.xml",
    "shared PPO (fair, lam 1.0)": "outputs/shared_fair_double/seed*/tripinfo_ep*.xml",
    "shared PPO (fair, lam 0.5)": "outputs/shared_fair_double_lambda_05/seed*/tripinfo_ep*.xml",
    "independent PPO (delay)": "outputs/ind_delay_double/seed*/tripinfo_ep*.xml",
    "independent PPO (fair, lam 1.0)": "outputs/ind_fair_double/seed*/tripinfo_ep*.xml",   
}
SIDE_ORIGINS = ("C", "D", "H", "G")
METRICS = ["finished", "avg_time_loss", "major_origin_avg_wait", "minor_origin_avg_wait", "minor_origin_max_wait"]


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def summarize(path):
    trips = ET.parse(path).getroot().findall("tripinfo")
    side = [t for t in trips if t.get("id")[2] in SIDE_ORIGINS]
    corr = [t for t in trips if t.get("id")[2] not in SIDE_ORIGINS]
    get = lambda ts, k: [float(t.get(k)) for t in ts]
    return {
        "finished": len(trips),
        "avg_time_loss": mean(get(trips, "timeLoss")),
        "major_origin_avg_wait": mean(get(corr, "waitingTime")),
        "minor_origin_avg_wait": mean(get(side, "waitingTime")),
        "minor_origin_max_wait": max(get(side, "waitingTime")) if side else float("nan"),
    }


rows = []
for name, pattern in CONTROLLERS.items():
    for path in sorted(glob.glob(pattern)):
        parent = os.path.basename(os.path.dirname(path))
        run = parent if parent.startswith("seed") else "fixed"
        rows.append({"controller": name, "run": run, **summarize(path)})

if not rows:
    raise SystemExit("No tripinfo files found. Check the paths in CONTROLLERS.")

episodes = pd.DataFrame(rows)
runs = episodes.groupby(["controller", "run"], as_index=False)[METRICS].mean()
order = [c for c in CONTROLLERS if c in set(runs["controller"])]
mean_df = runs.groupby("controller")[METRICS].mean().reindex(order)
std_df = runs.groupby("controller")[METRICS].std().reindex(order)
table = pd.concat([mean_df.round(1), std_df.round(1).add_suffix("_std")], axis=1)
table.insert(0, "n_seeds", runs.groupby("controller").size().reindex(order))
print(table.to_string())
table.to_csv("outputs/summary_double.csv")
print("Saved outputs/summary_double.csv")


plot_std = std_df.fillna(0)

# ---- comparison plots ----
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

plot_metrics = [
    ("avg_time_loss", "Average delay per vehicle (s)"),
    ("minor_origin_avg_wait", "Side-road average wait (s)"),
    ("minor_origin_max_wait", "Side-road maximum wait (s)"),
]

for ax, (metric, title) in zip(axes, plot_metrics):
    values = mean_df[metric]

    ax.bar(range(len(order)), values, alpha=0.5)
    ax.errorbar(range(len(order)), values, yerr=plot_std[metric],
                fmt="none", capsize=4, color="black")

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=25, ha="right")
    ax.set_title(title)
    ax.set_ylabel("Seconds (lower is better)")

plt.tight_layout()
plt.savefig("outputs/comparison_double.png", dpi=150)
print("Saved outputs/comparison_double.png")


