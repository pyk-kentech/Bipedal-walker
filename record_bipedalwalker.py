import os
os.environ["SDL_AUDIODRIVER"] = "dummy"

import numpy as np
import torch
import gymnasium as gym
from gymnasium.wrappers import RecordVideo

from bipedalwalker_final_ppo import ActorCritic, RunningMeanStd

MODEL_PATH = "checkpoints/bipedalwalker_final_seed42_best.pt"
VIDEO_DIR = "videos"
EPISODES = 5
SEED = 42
MAX_STEPS = 1600

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env = gym.make("BipedalWalker-v3", render_mode="rgb_array")
env = RecordVideo(
    env,
    video_folder=VIDEO_DIR,
    episode_trigger=lambda episode_id: True,
    name_prefix="bipedalwalker_seed42",
)

obs_dim = int(np.prod(env.observation_space.shape))
action_dim = int(np.prod(env.action_space.shape))

checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)

agent = ActorCritic(obs_dim, action_dim).to(device)
agent.load_state_dict(checkpoint["agent"])
agent.eval()

obs_rms = RunningMeanStd(env.observation_space.shape)
obs_rms.load_state_dict(checkpoint["obs_rms"])

for ep in range(EPISODES):
    obs, _ = env.reset(seed=SEED + ep)
    total_reward = 0.0

    for _ in range(MAX_STEPS):
        obs_norm = obs_rms.normalize(obs[None, :])
        obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=device)

        with torch.no_grad():
            action = agent.deterministic_action(obs_t).squeeze(0).cpu().numpy()

        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)

        if terminated or truncated:
            break

    print(f"episode {ep + 1}: reward={total_reward:.2f}")

env.close()
print(f"Saved videos to: {VIDEO_DIR}")
