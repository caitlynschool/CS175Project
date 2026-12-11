import glob, os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

SETTINGS = [
    ("delay_rush",       "λ=0 (delay-only)"),
    ("fair_lam0.1_rush", "λ=0.1"),
    ("fair_lam0.3_rush", "λ=0.3"),
    ("fair_rush",        "λ=1.0 (verify!)"),
    ("fair_lam3.0_rush", "λ=3.0"),
]

def load_monitor(path):
    df = pd.read_csv(path, skiprows=1)   # skip the '#{...}' header line
    df["steps"] = df["l"].cumsum()
    return df

fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
for ax, (name, label) in zip(axes, SETTINGS):
    for f in sorted(glob.glob(f"outputs/{name}/seed*/monitor.csv")):
        df = load_monitor(f)
        ax.plot(df["steps"], df["r"].rolling(10, min_periods=1).mean(),
                alpha=0.6, label=f.split("/")[-2])
    ax.set_title(label)
    ax.set_xlabel("training steps")
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
axes[0].set_ylabel("episode reward (10-ep rolling mean)")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig("results/training_curves.png", dpi=150)
print("saved results/training_curves.png")