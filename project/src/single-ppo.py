"""Train PPO on the sumo-rl single intersection.

Run from the root of the sumo-rl repo:
    python experiments/train_ppo_single.py --seed 0 --timesteps 50000

Outputs (per seed):
    outputs/ppo_single/seed{N}/train_*.csv     sumo-rl metrics during training
    outputs/ppo_single/seed{N}/eval_*.csv      metrics for the final evaluation episode
    outputs/ppo_single/seed{N}/tripinfo.xml    SUMO trip log from the eval episode
    models/ppo_single_seed{N}.zip              trained policy
    logs/ppo_single/                           TensorBoard logs
"""
import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sumo_rl import SumoEnvironment

NET = "nets/2way-single-intersection/single-intersection.net.xml"
ROUTE = "nets/2way-single-intersection/single-intersection-vhvh.rou.xml"


def make_env(out_prefix, seed, num_seconds, delta_time, extra_cmd=""):
    env = SumoEnvironment(
        net_file=NET,
        route_file=ROUTE,
        single_agent=True,
        use_gui=False,
        num_seconds=num_seconds,
        delta_time=delta_time,
        yellow_time=2,
        min_green=5,
        max_green=50,
        reward_fn="diff-waiting-time",  # sumo-rl default; swap for custom reward later
        sumo_seed=seed,
        out_csv_name=out_prefix,
        additional_sumo_cmd=extra_cmd,
    )
    return Monitor(env, filename=f"{out_prefix}_monitor")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--num-seconds", type=int, default=3600)
    p.add_argument("--delta-time", type=int, default=5)
    args = p.parse_args()

    out_dir = f"outputs/ppo_single/seed{args.seed}"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs/ppo_single", exist_ok=True)

    steps_per_episode = args.num_seconds // args.delta_time  # 720 by default

    env = make_env(f"{out_dir}/train", args.seed, args.num_seconds, args.delta_time)
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=steps_per_episode,  # one rollout = one episode
        batch_size=144,
        learning_rate=1e-4,
        gamma=0.99,
        ent_coef=0.01,
        seed=args.seed,
        tensorboard_log="logs/ppo_single",
        verbose=1,
    )
    model.learn(total_timesteps=args.timesteps, tb_log_name=f"seed{args.seed}")
    model.save(f"models/ppo_single_seed{args.seed}")
    env.close()

    # Evaluation: one deterministic episode with trip logging
    eval_env = make_env(
        f"{out_dir}/eval",
        args.seed + 1000,
        args.num_seconds,
        args.delta_time,
        extra_cmd=f"--tripinfo-output {out_dir}/tripinfo.xml",
    )
    obs, _ = eval_env.reset()
    episode_rewards = []
    waiting = []
    speed = []
    done, total = False, 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        episode_rewards.append(reward)
        waiting.append(info["system_mean_waiting_time"])
        speed.append(info["system_mean_speed"])
        total += reward
        done = terminated or truncated
    eval_env.close()
    print(f"Eval episode reward: {total:.2f}")

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.plot(np.cumsum(episode_rewards), label="Episode Rewards")
    plt.xlabel("env step")
    plt.title("Episode Reward Title")

    plt.subplot(1, 3, 2)
    plt.plot(waiting, label="Waiting Time")
    plt.xlabel("waiting time")
    plt.title("Waiting Time")

    plt.subplot(1, 3, 3)
    plt.plot(speed, label="Speed Time")
    plt.xlabel("Speed time")
    plt.title("Speed Time")

    df = pd.read_csv(
    f"{out_dir}/train_monitor.monitor.csv",
    skiprows=1
)

    plt.figure(figsize=(10, 5))

    plt.plot(df["r"], alpha=0.3, label="Episode Reward")
    plt.plot(
        df["r"].rolling(10).mean(),
        label="10 Episode Moving Average"
    )

    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("PPO Training Reward")
    plt.legend()
    plt.grid()
    plt.show()

    plt.show()


if __name__ == "__main__":
    main()