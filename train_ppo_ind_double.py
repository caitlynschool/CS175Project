"""
Train independent PPO (IPPO) on a double-intersection SUMO network.

Each traffic light has its own PPO policy, optimizer, and rollout buffer.
Both policies interact with the SAME SUMO simulation.

Examples:
    python train_ppo_ind_double.py --name ind_delay_rush --reward delay --route routes/double_rush.rou.xml


Outputs:
    outputs/<name>/seed<N>/agent_<ID>/progress.csv
    outputs/<name>/seed<N>/monitor.csv
    outputs/<name>/eval_summary.csv

Models:
    models/<name>_agent_<ID>_seed<N>.zip
"""

import argparse
import os

parser = argparse.ArgumentParser()

parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--timesteps", type=int, default=100_000)
parser.add_argument("--name", type=str, default="ppo_independent")

parser.add_argument(
    "--net",
    type=str,
    default="nets/double/network.net.xml"
)

parser.add_argument(
    "--route",
    type=str,
    default="routes/double_rush.rou.xml"
)

parser.add_argument(
    "--reward",
    choices=["delay", "fair"],
    default="delay"
)

parser.add_argument("--lam", type=float, default=1.0)
parser.add_argument("--eval-episodes", type=int, default=5)
parser.add_argument("--no-libsumo", action="store_true")

args = parser.parse_args()

# Set before importing sumo_rl or common.py.
if not args.no_libsumo:
    os.environ["LIBSUMO_AS_TRACI"] = "1"


import csv
import re

import numpy as np
import torch
import gymnasium as gym
import sumo_rl

from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

from common import (
    NUM_SECONDS,
    DELTA_TIME,
    YELLOW_TIME,
    MIN_GREEN,
    MAX_GREEN,
    STEPS_PER_EPISODE,
    EVAL_SEED_START,
    make_reward,
    write_summary,
)


# ---------------------------------------------------------
# Environment
# ---------------------------------------------------------

def make_env(seed=0, extra_cmd=""):
    """Create one shared SUMO simulation with multiple agents."""
    
    return sumo_rl.parallel_env(
        net_file=args.net,
        route_file=args.route,
        use_gui=False,
        num_seconds=NUM_SECONDS,
        delta_time=DELTA_TIME,
        yellow_time=YELLOW_TIME,
        min_green=MIN_GREEN,
        max_green=MAX_GREEN,
        single_agent=False,
        reward_fn=make_reward(args.reward, args.lam),
        sumo_seed=seed,
        sumo_warnings=False,
        additional_sumo_cmd=extra_cmd,
    )


# ---------------------------------------------------------
# Dummy environment
# ---------------------------------------------------------

class SpaceOnlyEnv(gym.Env):
    """
    Provides observation/action spaces to SB3.

    Actual observations and actions come from the shared
    PettingZoo SUMO environment, not this dummy environment.
    """

    def __init__(self, observation_space, action_space):
        super().__init__()

        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        obs = np.zeros(
            self.observation_space.shape,
            dtype=np.float32
        )

        return obs, {}

    def step(self, action):
        obs = np.zeros(
            self.observation_space.shape,
            dtype=np.float32
        )

        return obs, 0.0, True, False, {}


# ---------------------------------------------------------
# PPO agents
# ---------------------------------------------------------

def create_agents(env, agent_ids, seed, output_dir):
    """Create a completely independent PPO model for each light."""
    print("Agents:", env.possible_agents)
    models = {}

    for agent_id in env.possible_agents:
        print(agent_id)
        print("Observation space:", env.observation_space(agent_id))
        print("Action space:", env.action_space(agent_id))

    for i, agent in enumerate(agent_ids):

        obs_space = env.observation_space(agent)
        act_space = env.action_space(agent)

        if not isinstance(act_space, gym.spaces.Discrete):
            raise ValueError(
                f"Expected Discrete action space for {agent}, "
                f"got {act_space}"
            )

        dummy_env = SpaceOnlyEnv(obs_space, act_space)

        agent_name = re.sub(r"[^a-zA-Z0-9_-]", "_", str(agent))
        agent_dir = os.path.join(output_dir, f"agent_{agent_name}")

        os.makedirs(agent_dir, exist_ok=True)

        model = PPO(
            "MlpPolicy",
            dummy_env,

            n_steps=STEPS_PER_EPISODE,
            batch_size=144,

            learning_rate=3e-4,
            gamma=0.99,
            ent_coef=0.01,

            seed=seed + i,
            verbose=1,
            device="cpu",
        )

        model.set_logger(
            configure(agent_dir, ["stdout", "csv"])
        )

        models[agent] = model

        print(
            f"Created independent PPO agent for {agent}: "
            f"observation={obs_space.shape}, "
            f"actions={act_space.n}"
        )

    return models


# ---------------------------------------------------------
# Action selection
# ---------------------------------------------------------

def get_action(model, observation, deterministic=False):
    """Get an action and its value/log probability."""

    obs_tensor, _ = model.policy.obs_to_tensor(
        np.asarray(observation, dtype=np.float32)
    )

    with torch.no_grad():

        if deterministic:
            action, _ = model.predict(
                observation,
                deterministic=True
            )

            return int(action), None, None, None

        actions, values, log_probs = model.policy(obs_tensor)

    action = int(actions.cpu().numpy().reshape(-1)[0])

    return (
        action,
        actions.cpu().numpy(),
        values,
        log_probs,
    )


# ---------------------------------------------------------
# Training
# ---------------------------------------------------------

def train_episode(env, models, agent_ids):
    """
    Collect one synchronized episode of experience.

    Each agent receives its own:
        observations
        actions
        rewards
        rollout buffer

    SUMO advances only ONCE per timestep.
    """

    observations, infos = env.reset()

    episode_rewards = {agent: 0.0 for agent in agent_ids}

    episode_starts = {
        agent: True for agent in agent_ids
    }

    # Reset each independent rollout buffer.
    for model in models.values():
        model.rollout_buffer.reset()

    done = False
    steps = 0

    while not done and steps < STEPS_PER_EPISODE:

        actions = {}
        stored_actions = {}

        stored_values = {}
        stored_log_probs = {}

        # Each policy independently selects its action.
        for agent in agent_ids:

            action, action_array, value, log_prob = get_action(
                models[agent],
                observations[agent]
            )

            actions[agent] = action
            stored_actions[agent] = action_array
            stored_values[agent] = value
            stored_log_probs[agent] = log_prob

        # Advance the shared SUMO simulation exactly once.
        next_obs, rewards, terminations, truncations, infos = env.step(
            actions
        )

        done = all(
            terminations.get(agent, False)
            or truncations.get(agent, False)
            for agent in agent_ids
        )

        # Store each agent's experience separately.
        for agent in agent_ids:

            reward = float(rewards[agent])

            # Bootstrap time-limit truncations.
            if truncations.get(agent, False) and agent in next_obs:

                next_tensor, _ = models[agent].policy.obs_to_tensor(
                    np.asarray(next_obs[agent], dtype=np.float32)
                )

                with torch.no_grad():
                    next_value = models[agent].policy.predict_values(
                        next_tensor
                    )

                reward += models[agent].gamma * float(
                    next_value.item()
                )

            model = models[agent]

            model.rollout_buffer.add(
                np.asarray(
                    observations[agent],
                    dtype=np.float32
                ).reshape(1, -1),

                stored_actions[agent],

                np.array([reward], dtype=np.float32),

                np.array(
                    [episode_starts[agent]],
                    dtype=bool
                ),

                stored_values[agent],

                stored_log_probs[agent],
            )

            episode_rewards[agent] += float(rewards[agent])

            episode_starts[agent] = done

        observations = next_obs
        steps += 1

    # Update each PPO policy independently.
    for agent in agent_ids:

        model = models[agent]

        if not model.rollout_buffer.full:
            raise RuntimeError(
                f"Agent {agent} collected "
                f"{model.rollout_buffer.buffer_size if model.rollout_buffer.full else steps} "
                f"steps, but expected {STEPS_PER_EPISODE}. "
                "Check the environment episode length."
            )

        # The episode ends at the one-hour simulation limit.
        last_values = torch.zeros(
            1,
            device=model.device
        )

        model.rollout_buffer.compute_returns_and_advantage(
            last_values=last_values,
            dones=np.array([True], dtype=bool),
        )

        model.num_timesteps += steps

        model._current_progress_remaining = max(
            0.0,
            1.0 - model.num_timesteps / args.timesteps
        )

        model.train()

        model.logger.dump(model.num_timesteps)

    return episode_rewards, steps


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

def evaluate_episode(env, models, agent_ids):
    """Evaluate both independent agents in one SUMO simulation."""

    observations, infos = env.reset()

    episode_rewards = {agent: 0.0 for agent in agent_ids}

    waits = []
    stopped = []

    done = False

    while not done:

        actions = {}

        for agent in agent_ids:

            action, _, _, _ = get_action(
                models[agent],
                observations[agent],
                deterministic=True
            )

            actions[agent] = action

        observations, rewards, terminations, truncations, infos = env.step(
            actions
        )

        for agent in agent_ids:
            episode_rewards[agent] += float(rewards[agent])

        # System-wide metrics should only be recorded once per step.
        first_info = next(iter(infos.values()), {})

        waits.append(
            first_info.get("system_mean_waiting_time", np.nan)
        )

        stopped.append(
            first_info.get("system_total_stopped", np.nan)
        )

        done = all(
            terminations.get(agent, False)
            or truncations.get(agent, False)
            for agent in agent_ids
        )

    return {
        "total_reward": float(
            np.mean(list(episode_rewards.values()))
        ),
        "mean_waiting_time": float(np.nanmean(waits)),
        "max_stopped": float(np.nanmax(stopped)),
        **{
            f"reward_{agent}": float(episode_rewards[agent])
            for agent in agent_ids
        },
    }


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    out_dir = os.path.join(
        "outputs",
        args.name,
        f"seed{args.seed}"
    )

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # One environment shared by all agents.
    env = make_env(seed=args.seed)

    agent_ids = list(env.possible_agents)

    print("\nIndependent PPO training")
    print("------------------------")
    print("Agents:", agent_ids)
    print("Training timesteps per agent:", args.timesteps)
    print("Steps per episode:", STEPS_PER_EPISODE)

    models = create_agents(
        env,
        agent_ids,
        args.seed,
        out_dir
    )

    # ---- Training ----

    episode = 0
    total_steps = 0

    monitor_path = os.path.join(out_dir, "monitor.csv")

    with open(monitor_path, "w", newline="") as f:

        fieldnames = [
            "episode",
            "steps",
        ] + [
            f"reward_{agent}" for agent in agent_ids
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        while total_steps < args.timesteps:

            rewards, steps = train_episode(
                env,
                models,
                agent_ids
            )

            total_steps += steps
            episode += 1

            row = {
                "episode": episode,
                "steps": steps,
            }

            for agent in agent_ids:
                row[f"reward_{agent}"] = rewards[agent]

            writer.writerow(row)
            f.flush()

            print(
                f"[Episode {episode}] "
                f"steps={total_steps} "
                f"rewards={rewards}"
            )

    env.close()

    # ---- Save independent models ----

    for agent, model in models.items():

        agent_name = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            str(agent)
        )

        model_path = os.path.join(
            "models",
            f"{args.name}_agent_{agent_name}_seed{args.seed}"
        )

        model.save(model_path)

        print(f"Saved {agent}: {model_path}.zip")

    # ---- Evaluation ----

    rows = []

    for ep in range(args.eval_episodes):

        eval_seed = EVAL_SEED_START + ep

        extra = f"--tripinfo-output {out_dir}/tripinfo_ep{ep}.xml"

        eval_env = make_env(
            seed=eval_seed,
            extra_cmd=extra
        )

        result = evaluate_episode(
            eval_env,
            models,
            agent_ids
        )

        eval_env.close()

        rows.append({
            "episode": ep,
            "sumo_seed": eval_seed,
            **result,
        })

        print(
            f"[Eval {ep}] "
            f"mean waiting time: "
            f"{result['mean_waiting_time']:.2f} s"
        )

    write_summary(
        rows,
        os.path.join(out_dir, "eval_summary.csv")
    )

    print("\nIndependent PPO training complete.")


if __name__ == "__main__":
    main()