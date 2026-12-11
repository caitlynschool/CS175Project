import glob, os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)
N_LIGHTS = 2   # rows per simulated episode in the shared double runs

def load_monitor_double(path):
    df = pd.read_csv(path, skiprows=1)
    df["sim_episode"] = df.index // N_LIGHTS          # two rows per episode
    # average the two lights' rewards within each episode
    ep = df.groupby("sim_episode")["r"].mean().reset_index()
    ep["steps"] = (ep["sim_episode"] + 1) * 720        # steps per light
    return ep

fig, ax = plt.subplots(figsize=(5, 3.8))
for f in sorted(glob.glob("outputs/shared_delay_double/seed*/monitor.csv")):
    ep = load_monitor_double(f)
    ax.plot(ep["steps"], ep["r"].rolling(10, min_periods=1).mean(),
            alpha=0.6, label=f.split("/")[-2])
ax.set_title("Shared PPO, delay-only (double)")
ax.set_xlabel("training steps (per light)")
ax.set_ylabel("episode reward (10-ep rolling mean)")
ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig("results/training_curves_double.png", dpi=150)