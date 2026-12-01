"""Train parameter-sharing PPO, then evaluate on fixed seeds.

Runs on the single intersection by default (settings come from common.py). With one
light there is nothing to share, so this is effectively single-agent PPO; use it
as a sanity check. The same code accepts a multi-light network via --net/--route.

Examples (repo root, venv active):
    python train_ppo_shared.py --name shared_delay_rush --reward delay --route routes/single_rush.rou.xml
    python train_ppo_shared.py --name shared_fair_rush  --reward fair --lam 1.0 --route routes/single_rush.rou.xml

Outputs in outputs/<name>/seed<N>/ : monitor.csv (one row per light per episode),
progress.csv, eval_summary.csv, tripinfo_ep<K>.xml.
Model: models/<name>_seed<N>.zip
"""
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--timesteps", type=int, default=100_000,
                    help="environment decision steps (NOT multiplied by number of lights)")
parser.add_argument("--name", type=str, default="ppo_shared")
parser.add_argument("--net", type=str, default=None, help="default: NET in common.py")
parser.add_argument("--route", type=str, default=None, help="default: ROUTE in common.py")
parser.add_argument("--reward", choices=["delay", "fair"], default="delay")
parser.add_argument("--lam", type=float, default=1.0, help="fairness weight (reward=fair)")
parser.add_argument("--eval-episodes", type=int, default=5)
parser.add_argument("--no-libsumo", action="store_true")
args = parser.parse_args()

# Must be set BEFORE importing sumo_rl / common so libsumo is used (much faster).
if not args.no_libsumo:
    os.environ["LIBSUMO_AS_TRACI"] = "1"

import numpy as np  # noqa: E402
import sumo_rl  # noqa: E402
from gymnasium import spaces  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.vec_env import VecEnv, VecMonitor  # noqa: E402

from common import (DELTA_TIME, EVAL_SEED_START, MAX_GREEN, MIN_GREEN,  # noqa: E402
                    MINOR_LANE_PREFIXES, NET, NUM_SECONDS, ROUTE,
                    STEPS_PER_EPISODE, YELLOW_TIME, make_reward, write_summary)


class SharedPolicyVecEnv(VecEnv):
    """Presents each traffic light in ONE SUMO simulation as a VecEnv slot.

    SB3 then runs one policy over all slots, which is parameter sharing. It also
    computes returns/advantages separately for each slot, so experience from
    different lights is never chained together.
    """

    def __init__(self, sumo_env):
        self.env = sumo_env
        self.ts_ids = list(sumo_env.ts_ids)
        n = len(self.ts_ids)

        # A shared network needs one action meaning/size for every light.
        action_sizes = {ts: int(sumo_env.action_spaces(ts).n) for ts in self.ts_ids}
        if len(set(action_sizes.values())) != 1:
            raise ValueError(f"Lights have different numbers of phases: {action_sizes}")

        # Observations must also line up feature by feature. Equal length is
        # required here; zero-padding would silently mix up lane features.
        obs_sizes = {ts: sumo_env.observation_spaces(ts).shape[0] for ts in self.ts_ids}
        if len(set(obs_sizes.values())) != 1:
            raise ValueError(f"Lights have different observation sizes: {obs_sizes}")

        base = sumo_env.observation_spaces(self.ts_ids[0])
        # A one-hot light ID lets the shared network tell lights apart. With one
        # light it carries no information, so leave the observation unchanged.
        self.ids = np.eye(n, dtype=np.float32) if n > 1 else np.zeros((1, 0), np.float32)
        extra = self.ids.shape[1]
        obs_space = spaces.Box(
            low=np.concatenate([base.low, np.zeros(extra)]).astype(np.float32),
            high=np.concatenate([base.high, np.ones(extra)]).astype(np.float32),
            dtype=np.float32,
        )
        self.render_mode = None  # VecEnv.__init__ asks for this attribute
        super().__init__(n, obs_space, spaces.Discrete(action_sizes[self.ts_ids[0]]))
        self._actions = None

    def _stack(self, obs_dict):
        # Fixed light order: slot i is always self.ts_ids[i].
        return np.stack([
            np.concatenate([obs_dict[ts], self.ids[i]]).astype(np.float32)
            for i, ts in enumerate(self.ts_ids)
        ])

    def _reset_sim(self, seed=None):
        return self._stack(self.env.reset(seed=seed))

    def reset(self):
        seed = self._seeds[0]  # set by model's seeding; None afterwards
        obs = self._reset_sim(seed)
        self._reset_seeds()
        return obs

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        action_dict = {ts: int(a) for ts, a in zip(self.ts_ids, self._actions)}
        obs_dict, reward_dict, done_dict, info = self.env.step(action_dict)

        # With the same delta_time for all lights, all of them report every step.
        obs = self._stack(obs_dict)
        rewards = np.array([reward_dict[ts] for ts in self.ts_ids], dtype=np.float32)
        done = bool(done_dict["__all__"])
        dones = np.full(self.num_envs, done)
        infos = [dict(info) for _ in self.ts_ids]

        if done:
            # sumo-rl episodes end on a time limit, so tell SB3 to bootstrap the
            # value of the final state instead of treating it as terminal.
            for i in range(self.num_envs):
                infos[i]["terminal_observation"] = obs[i]
                infos[i]["TimeLimit.truncated"] = True
            obs = self._reset_sim()  # VecEnvs must auto-reset
        return obs, rewards, dones, infos

    def close(self):
        self.env.close()

    # Required by the VecEnv interface. All slots share one simulator object.
    def get_attr(self, attr_name, indices=None):
        return [getattr(self.env, attr_name, None) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self.env, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        result = getattr(self.env, method_name)(*method_args, **method_kwargs)
        return [result for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]


def make_shared_env(seed, reward_fn="diff-waiting-time", extra_cmd=""):
    """Same settings as common.make_env(), but with sumo-rl's multi-agent
    (dictionary) interface, which also works when there is only one light."""
    sumo_env = sumo_rl.SumoEnvironment(
        net_file=args.net or NET,
        route_file=args.route or ROUTE,
        out_csv_name=None,
        single_agent=False,
        use_gui=False,
        num_seconds=NUM_SECONDS,
        delta_time=DELTA_TIME,
        yellow_time=YELLOW_TIME,
        min_green=MIN_GREEN,
        max_green=MAX_GREEN,
        reward_fn=reward_fn,
        fixed_ts=False,
        sumo_seed=seed,
        sumo_warnings=False,
        additional_sumo_cmd=extra_cmd,
    )
    return SharedPolicyVecEnv(sumo_env)


def check_minor_lanes(env):
    """The fairness penalty is silently 0 if no lane names match, so fail loudly."""
    for ts in env.ts_ids:
        lanes = env.env.traffic_signals[ts].lanes
        if not any(lane.startswith(MINOR_LANE_PREFIXES) for lane in lanes):
            env.close()
            raise ValueError(f"Light {ts} has no lanes matching {MINOR_LANE_PREFIXES}: {lanes}")


def run_shared_episode(env, model):
    """Run one evaluation episode with the greedy (deterministic) shared policy."""
    # Call the simulator directly: VecEnv auto-reset would start an extra SUMO
    # run at the end and could overwrite the tripinfo file.
    obs = env._reset_sim()
    done, waits, stopped = False, [], []
    returns = np.zeros(env.num_envs)
    while not done:
        actions, _ = model.predict(obs, deterministic=True)
        obs_dict, rewards, dones, info = env.env.step(
            {ts: int(a) for ts, a in zip(env.ts_ids, actions)})
        obs = env._stack(obs_dict)
        returns += [rewards[ts] for ts in env.ts_ids]
        waits.append(info.get("system_mean_waiting_time", np.nan))
        stopped.append(info.get("system_total_stopped", np.nan))
        done = dones["__all__"]
    # Same columns and definitions as common.run_episode().
    return {
        "total_reward": float(returns.mean()),  # average per light
        "mean_waiting_time": float(np.nanmean(waits)),
        "max_stopped": float(np.nanmax(stopped)),
    }


def main():
    out_dir = os.path.join("outputs", args.name, f"seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)
    tag = f"{args.name}_seed{args.seed}"

    # ---- training ----
    raw_env = make_shared_env(args.seed, reward_fn=make_reward(args.reward, args.lam))
    if args.reward == "fair":
        check_minor_lanes(raw_env)
    n_agents = raw_env.num_envs
    print(f"Sharing one policy across {n_agents} lights: {raw_env.ts_ids}")
    env = VecMonitor(raw_env, filename=os.path.join(out_dir, "monitor.csv"))

    model = PPO(
        "MlpPolicy", env,
        n_steps=STEPS_PER_EPISODE,    # per light: one rollout = one episode
        batch_size=144 * n_agents,    # keeps 5 minibatches per epoch, as in single-agent
        learning_rate=3e-4,
        gamma=0.99,
        ent_coef=0.01,
        seed=args.seed,
        verbose=1,
        device="cpu",
    )
    model.set_logger(configure(out_dir, ["stdout", "csv"]))
    # SB3 counts one timestep per light, so scale to get the requested sim steps.
    model.learn(total_timesteps=args.timesteps * n_agents)
    model.save(os.path.join("models", tag))
    env.close()

    # ---- evaluation: same seeds (1000, 1001, ...) as evaluate.py ----
    rows = []
    for ep in range(args.eval_episodes):
        seed = EVAL_SEED_START + ep
        tripinfo = os.path.join(out_dir, f"tripinfo_ep{ep}.xml")
        eval_env = make_shared_env(seed, extra_cmd=f"--tripinfo-output {tripinfo}")
        res = run_shared_episode(eval_env, model)
        eval_env.close()  # SUMO finishes writing tripinfo here
        rows.append({"episode": ep, "sumo_seed": seed, **res})
        print(f"[eval {ep}] mean waiting time {res['mean_waiting_time']:.2f} s")

    write_summary(rows, os.path.join(out_dir, "eval_summary.csv"))
    print(f"Done. Model: models/{tag}.zip   Outputs: {out_dir}/")


if __name__ == "__main__":
    main()