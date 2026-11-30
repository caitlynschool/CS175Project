"""Train PPO on the single intersection, then evaluate on fixed seeds.

Examples (repo root, venv active):
    python train_ppo_single.py --name delay_rush --reward delay --route routes/single_rush.rou.xml
    python train_ppo_single.py --name fair_rush  --reward fair --lam 1.0 --route routes/single_rush.rou.xml

Outputs in outputs/<name>/seed<N>/ : monitor.csv, progress.csv, eval_summary.csv,
tripinfo_ep<K>.xml (one per evaluation episode).  Model: models/<name>_seed<N>.zip
"""
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--timesteps", type=int, default=100_000)
parser.add_argument("--name", type=str, default="ppo_single")
parser.add_argument("--route", type=str, default=None)
parser.add_argument("--reward", choices=["delay", "fair"], default="delay")
parser.add_argument("--lam", type=float, default=1.0, help="fairness weight (reward=fair)")
parser.add_argument("--eval-episodes", type=int, default=5)
parser.add_argument("--no-libsumo", action="store_true")
args = parser.parse_args()

# Must be set BEFORE importing sumo_rl / common so libsumo is used (much faster).
if not args.no_libsumo:
    os.environ["LIBSUMO_AS_TRACI"] = "1"

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402

from common import (EVAL_SEED_START, ROUTE, STEPS_PER_EPISODE, make_env,  # noqa: E402
                    make_reward, run_episode, write_summary)


def main():
    route = args.route or ROUTE
    out_dir = os.path.join("outputs", args.name, f"seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)
    tag = f"{args.name}_seed{args.seed}"

    # ---- training ----
    env = make_env(
        seed=args.seed,
        route=route,
        reward_fn=make_reward(args.reward, args.lam),
        monitor_path=out_dir,     # -> monitor.csv with per-episode reward
    )
    model = PPO(
        "MlpPolicy", env,
        n_steps=STEPS_PER_EPISODE,   # one rollout = one episode (720 steps)
        batch_size=144,
        learning_rate=3e-4,
        gamma=0.99,
        ent_coef=0.01,
        seed=args.seed,
        verbose=1,
        device="cpu",
    )
    model.set_logger(configure(out_dir, ["stdout", "csv"]))
    model.learn(total_timesteps=args.timesteps)
    model.save(os.path.join("models", tag))
    env.close()

    # ---- evaluation: same seeds (1000, 1001, ...) as evaluate.py ----
    rows = []
    for ep in range(args.eval_episodes):
        seed = EVAL_SEED_START + ep
        eval_env = make_env(
            seed=seed,
            route=route,
            extra_cmd=f"--tripinfo-output {out_dir}/tripinfo_ep{ep}.xml",
        )
        res = run_episode(eval_env, model)
        eval_env.close()
        rows.append({"episode": ep, "sumo_seed": seed, **res})
        print(f"[eval {ep}] mean waiting time {res['mean_waiting_time']:.2f} s")

    write_summary(rows, os.path.join(out_dir, "eval_summary.csv"))
    print(f"Done. Model: models/{tag}.zip   Outputs: {out_dir}/")


if __name__ == "__main__":
    main()