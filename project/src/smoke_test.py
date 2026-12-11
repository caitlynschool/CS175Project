import os
import sumo_rl
from stable_baselines3 import PPO

NETS = "nets/2way-single-intersection"
os.makedirs("outputs", exist_ok=True)

env = sumo_rl.SumoEnvironment(
    net_file=f"{NETS}/single-intersection.net.xml",
    route_file=f"{NETS}/single-intersection-vhvh.rou.xml",
    out_csv_name="outputs/smoke",
    single_agent=True,
    use_gui=False,
    num_seconds=3600,
    delta_time=5,
    yellow_time=3,
    min_green=5,
    max_green=50,
)

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=5000)
print("Smoke test passed")
