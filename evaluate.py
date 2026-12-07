"""Evaluate a trained PPO model or the fixed-timer baseline, optionally in the GUI.

Examples (repo root, venv active):
    python evaluate.py --fixed                                   # fixed-timer, 5 seeds
    python evaluate.py --model models/ppo_single_seed0.zip       # trained agent, 5 seeds
    python evaluate.py --fixed --gui --delay 50 --episodes 1     # watch the fixed timer
    python evaluate.py --model models/ppo_single_seed0.zip --gui --delay 50 --episodes 1

Uses the same environment settings (common.py) and the same evaluation seeds
(1000, 1001, ...) as train_ppo_single.py, so results are directly comparable.

Outputs in outputs/eval_<tag>/ :
    sumo_ep<K>_conn*.csv, tripinfo_ep<K>.xml, eval_summary.csv
GUI needs XQuartz running.
"""
import argparse
import os

from stable_baselines3 import PPO  # noqa: E402

from common import (EVAL_SEED_START, ROUTE, NET, make_env, run_episode,  # noqa: E402
                    write_summary)

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default=None, help="path to a PPO .zip")
parser.add_argument("--fixed", action="store_true",
                    help="ignore the agent; use the network's fixed signal program")
parser.add_argument("--gui", action="store_true")
parser.add_argument("--delay", type=int, default=0, help="GUI delay in ms per step")
parser.add_argument("--episodes", type=int, default=5)
parser.add_argument("--tag", type=str, default=None)
parser.add_argument("--route", type=str, default=None,
                    help="route file override (defaults to the one in common.py)")
parser.add_argument("--net", default=NET)
args = parser.parse_args()

if not args.fixed and args.model is None:
    parser.error("provide --model, or use --fixed")

# libsumo can't drive the GUI, so only use it for headless runs.
if args.gui:
    os.environ.pop("LIBSUMO_AS_TRACI", None)
else:
    os.environ["LIBSUMO_AS_TRACI"] = "1"



tag = args.tag or ("fixed" if args.fixed else os.path.splitext(os.path.basename(args.model))[0])
out_dir = os.path.join("outputs", f"eval_{tag}")
os.makedirs(out_dir, exist_ok=True)

model = None if args.fixed else PPO.load(args.model, device="cpu")

rows = []
for ep in range(args.episodes):
    seed = EVAL_SEED_START + ep
    extra = f"--tripinfo-output {out_dir}/tripinfo_ep{ep}.xml"
    if args.gui and args.delay > 0:
        extra += f" --delay {args.delay}"
    env = make_env(
        out_prefix=f"{out_dir}/sumo_ep{ep}",
        seed=seed,
        route=args.route or ROUTE,
        use_gui=args.gui,
        fixed_ts=args.fixed,
        extra_cmd=extra,
        net=args.net,
    )
    res = run_episode(env, model)
    env.close()
    res = {"episode": ep, "sumo_seed": seed, **res}
    rows.append(res)
    print(f"[{tag} {ep}] reward {res['total_reward']:.1f} | "
          f"mean waiting time {res['mean_waiting_time']:.2f} s | "
          f"max stopped {res['max_stopped']:.0f}")

write_summary(rows, os.path.join(out_dir, "eval_summary.csv"))
print(f"Wrote results to {out_dir}/")