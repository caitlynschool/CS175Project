"""Shared settings so training, evaluation, and the fixed-timer baseline all run in
IDENTICAL environments. Change simulator settings here, nowhere else.

IMPORTANT: scripts must set os.environ["LIBSUMO_AS_TRACI"] = "1" (if they want libsumo)
BEFORE importing this module, because it imports sumo_rl.
"""
import csv

import numpy as np
import sumo_rl
from stable_baselines3.common.monitor import Monitor

NET = "nets/2way-single-intersection/single-intersection.net.xml"
ROUTE = "nets/2way-single-intersection/single-intersection-vhvh.rou.xml"

NUM_SECONDS = 3600     # one episode = 1 simulated hour
DELTA_TIME = 5         # agent acts every 5 s -> 720 steps per episode
YELLOW_TIME = 2        # sumo-rl default; was 3 in the smoke test. Pick one and keep it.
MIN_GREEN = 5
MAX_GREEN = 50
STEPS_PER_EPISODE = NUM_SECONDS // DELTA_TIME

# Evaluation always uses these seeds (1000, 1001, ...), different from training seeds,
# so every controller (PPO, fixed timer, later reward variants) sees the same traffic.
EVAL_SEED_START = 1000


def make_env(out_prefix=None, seed=0, route=ROUTE, net=NET,
             reward_fn="diff-waiting-time", use_gui=False, fixed_ts=False,
             extra_cmd="", monitor_path=None):
    """Build the single-intersection env.

    out_prefix   : sumo-rl per-step CSV prefix (None = don't write CSVs)
    reward_fn    : swap in the custom reward here later (step 4)
    fixed_ts     : True = ignore the agent, use the network's fixed signal program
    extra_cmd    : extra SUMO flags, e.g. "--tripinfo-output path.xml"
    monitor_path : DIRECTORY for Monitor's monitor.csv (per-episode reward/length), or None
    """
    env = sumo_rl.SumoEnvironment(
        net_file=net,
        route_file=route,
        out_csv_name=out_prefix,
        single_agent=True,
        use_gui=use_gui,
        num_seconds=NUM_SECONDS,
        delta_time=DELTA_TIME,
        yellow_time=YELLOW_TIME,
        min_green=MIN_GREEN,
        max_green=MAX_GREEN,
        reward_fn=reward_fn,
        fixed_ts=fixed_ts,
        sumo_seed=seed,
        sumo_warnings=False,
        additional_sumo_cmd=extra_cmd,
    )
    return Monitor(env, monitor_path)


def run_episode(env, model=None):
    """Run one episode. model=None means 'send action 0' (use with fixed_ts=True)."""
    obs, _ = env.reset()
    done, total = False, 0.0
    waits, stopped = [], []
    while not done:
        if model is None:
            action = 0
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total += reward
        waits.append(info.get("system_mean_waiting_time", np.nan))
        stopped.append(info.get("system_total_stopped", np.nan))
    return {
        "total_reward": float(total),
        "mean_waiting_time": float(np.nanmean(waits)),
        "max_stopped": float(np.nanmax(stopped)),
    }


def write_summary(rows, path):
    """rows: list of dicts with the same keys -> CSV."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

# ---------------- custom rewards ----------------
# Incoming lanes of the MINOR (vertical) road. Lane IDs look like "n_t_0", "s_t_0".
MINOR_LANE_PREFIXES = ("n_t", "s_t", "CB2", "DB2", "GE2", "HE2")


def minor_max_wait(ts):
    """Longest waiting time (s) of any vehicle on the minor-road lanes right now.
    SUMO's accumulated waiting time covers roughly the last 100 s."""
    longest = 0.0
    for lane in ts.lanes:
        if lane.startswith(MINOR_LANE_PREFIXES):
            for veh in ts.sumo.lane.getLastStepVehicleIDs(lane):
                longest = max(longest, ts.sumo.vehicle.getAccumulatedWaitingTime(veh))
    return longest


def make_reward(kind, lam=1.0):
    """kind='delay' -> sumo-rl's default reward (change in total waiting time).
    kind='fair'  -> default reward MINUS lam * (longest minor-road wait / 100).
    lam controls how much the agent cares about the minor road (lam=0 is the baseline)."""
    if kind == "delay":
        return "diff-waiting-time"

    seen = {"printed": False}

    def fair_reward(ts):
        if not seen["printed"]:
            print("Fairness reward: minor-road lanes =",
                  [l for l in ts.lanes if l.startswith(MINOR_LANE_PREFIXES)])
            seen["printed"] = True
        delay_term = ts._diff_waiting_time_reward()
        return delay_term - lam * minor_max_wait(ts) / 100.0

    return fair_reward