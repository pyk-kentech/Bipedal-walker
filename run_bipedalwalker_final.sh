#!/usr/bin/env bash
set -euo pipefail

# Run from the folder containing bipedalwalker_final_ppo.py
# Choose one mode below.

# 1) Main single strong run. Recommended when CPU is limited.
python bipedalwalker_final_ppo.py \
  --total_timesteps 1200000 \
  --num_envs 8 \
  --rollout_steps 1024 \
  --update_epochs 10 \
  --seed 42

# 2) After training, evaluate the best checkpoint.
python bipedalwalker_final_ppo.py \
  --mode test \
  --model_path checkpoints/bipedalwalker_final_seed42_best.pt \
  --test_episodes 30 \
  --seed 42
