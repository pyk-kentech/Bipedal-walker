# Bipedal Walker PPO

Competition-oriented PPO agent for `Gymnasium` `BipedalWalker-v3`.

## Contents

- `bipedalwalker_final_ppo.py`: standalone PPO training and evaluation script
- `record_bipedalwalker.py`: video recording script for a trained checkpoint
- `checkpoints/`: trained model weights
- `results/`: training curves and logged metrics
- `logs/`: evaluation logs
- `videos/`: recorded rollout videos

## Setup

```bash
pip install torch numpy gymnasium "gymnasium[box2d]"
```

## Train

```bash
python bipedalwalker_final_ppo.py \
  --total_timesteps 1200000 \
  --num_envs 8 \
  --rollout_steps 1024 \
  --update_epochs 10 \
  --seed 42
```

## Evaluate

```bash
python bipedalwalker_final_ppo.py \
  --mode test \
  --model_path checkpoints/bipedalwalker_final_seed42_best.pt \
  --test_episodes 30 \
  --seed 42
```

## Record Video

```bash
python record_bipedalwalker.py
```

## Result Snapshot

- Evaluation checkpoint: `checkpoints/KEEP_seed42_mean304.pt`
- Test summary: mean reward `303.98`, std `1.75`, min `300.00`, max `306.58`
- Success rule: episode reward `>= 300`
- Success rate: `100%` over `30` test episodes

## Demo Video

<video src="videos/bipedalwalker_seed42-episode-0.mp4" controls muted width="720"></video>

If the embedded player does not render in your viewer, open the raw file here:
[videos/bipedalwalker_seed42-episode-0.mp4](videos/bipedalwalker_seed42-episode-0.mp4)
