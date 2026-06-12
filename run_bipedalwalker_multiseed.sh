#!/usr/bin/env bash
set -e

mkdir -p logs checkpoints results

# 이미 seed42가 좋게 나왔으니 보존하고, 추가 seed만 돌립니다.
# CPU 여유가 많으면 3개 병렬, 부족하면 마지막 줄의 & 제거하고 순차 실행하세요.

python bipedalwalker_final_ppo.py \
  --total_timesteps 1200000 \
  --num_envs 8 \
  --rollout_steps 1024 \
  --update_epochs 10 \
  --learning_rate 2.5e-4 \
  --ent_coef 0.0005 \
  --seed 123 \
  --model_path checkpoints/bipedalwalker_final_seed123_best.pt \
  --metrics_path results/bipedalwalker_final_seed123.csv \
  > logs/seed123.log 2>&1 &

python bipedalwalker_final_ppo.py \
  --total_timesteps 1200000 \
  --num_envs 8 \
  --rollout_steps 1024 \
  --update_epochs 10 \
  --learning_rate 2.5e-4 \
  --ent_coef 0.0005 \
  --seed 999 \
  --model_path checkpoints/bipedalwalker_final_seed999_best.pt \
  --metrics_path results/bipedalwalker_final_seed999.csv \
  > logs/seed999.log 2>&1 &

python bipedalwalker_final_ppo.py \
  --total_timesteps 1200000 \
  --num_envs 8 \
  --rollout_steps 1024 \
  --update_epochs 10 \
  --learning_rate 2.0e-4 \
  --ent_coef 0.0003 \
  --seed 2026 \
  --model_path checkpoints/bipedalwalker_final_seed2026_best.pt \
  --metrics_path results/bipedalwalker_final_seed2026.csv \
  > logs/seed2026.log 2>&1 &

wait
echo "All multi-seed runs finished."
