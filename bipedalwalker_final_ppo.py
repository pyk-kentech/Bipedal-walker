#!/usr/bin/env python3
"""
EL5001 BipedalWalker final PPO trainer.

Standalone competition-oriented PPO implementation for Gymnasium BipedalWalker-v3.
It does NOT modify the environment scoring rule. Evaluation uses raw episode reward,
and reports success when reward >= 300.

Recommended quick start:
    pip install torch numpy gymnasium "gymnasium[box2d]"
    python bipedalwalker_final_ppo.py --total_timesteps 1200000 --num_envs 8 --seed 42

Evaluate:
    python bipedalwalker_final_ppo.py --mode test --model_path checkpoints/bipedalwalker_final_seed42_best.pt --test_episodes 30

Render:
    python bipedalwalker_final_ppo.py --mode test --model_path checkpoints/bipedalwalker_final_seed42_best.pt --test_episodes 5 --render
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# -----------------------------
# Reproducibility and statistics
# -----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RunningMeanStd:
    """Numerically stable running mean/std for observation normalization."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == len(self.mean.shape):
            x = x[None, ...]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count: int) -> None:
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        self.mean = new_mean
        self.var = m2 / total_count
        self.count = total_count

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        x = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(x, -clip, clip).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])


# -----------------------------
# Network
# -----------------------------

def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """Tanh-squashed Gaussian actor and separate value critic."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_size: int = 256, init_log_std: float = -0.5):
        super().__init__()
        self.actor_body = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
        )
        self.actor_mean = layer_init(nn.Linear(hidden_size, action_dim), std=0.01)
        self.actor_log_std = nn.Parameter(torch.full((1, action_dim), float(init_log_std)))

        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, 1), std=1.0),
        )

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def _distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        features = self.actor_body(obs)
        mean = self.actor_mean(features)
        log_std = torch.clamp(self.actor_log_std.expand_as(mean), -5.0, 1.0)
        return torch.distributions.Normal(mean, torch.exp(log_std))

    def action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        dist = self._distribution(obs)
        if action is None:
            raw_action = dist.rsample()
            action = torch.tanh(raw_action)
        else:
            # Inverse tanh for log-probability of previously squashed actions.
            action = torch.clamp(action, -0.999999, 0.999999)
            raw_action = torch.atanh(action)

        # Change-of-variables correction for tanh-squashed Gaussian.
        log_prob = dist.log_prob(raw_action) - torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1)
        # Exact tanh entropy is not closed-form here; base Gaussian entropy is a stable exploration proxy.
        entropy = dist.entropy().sum(dim=-1)
        value = self.value(obs)
        return action, log_prob, entropy, value

    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        dist = self._distribution(obs)
        return torch.tanh(dist.mean)


# -----------------------------
# Environment helpers
# -----------------------------

def make_env(seed: int, render: bool = False) -> gym.Env:
    render_mode = "human" if render else None
    env = gym.make("BipedalWalker-v3", render_mode=render_mode)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


def reset_envs(envs: list[gym.Env], seed: int) -> np.ndarray:
    observations = []
    for idx, env in enumerate(envs):
        obs, _ = env.reset(seed=seed + idx)
        observations.append(obs.astype(np.float32))
    return np.asarray(observations, dtype=np.float32)


def close_envs(envs: list[gym.Env]) -> None:
    for env in envs:
        env.close()


@dataclass
class TrainStatus:
    update: int
    global_step: int
    last_return: float
    mean_return_20: float
    best_mean_return_20: float
    loss: float
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    learning_rate: float


# -----------------------------
# I/O
# -----------------------------

def ensure_parent(path: str | Path) -> None:
    parent = Path(path).expanduser().resolve().parent
    parent.mkdir(parents=True, exist_ok=True)


def write_csv_row(path: str, row: dict[str, Any]) -> None:
    ensure_parent(path)
    path_obj = Path(path)
    write_header = not path_obj.exists()
    with path_obj.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(path: str, agent: ActorCritic, obs_rms: RunningMeanStd, optimizer, args, status: TrainStatus) -> None:
    ensure_parent(path)
    torch.save(
        {
            "agent": agent.state_dict(),
            "obs_rms": obs_rms.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": vars(args),
            "status": status.__dict__,
        },
        path,
    )


def default_paths(args) -> None:
    if args.model_path is None:
        args.model_path = f"checkpoints/bipedalwalker_final_seed{args.seed}_best.pt"
    if args.final_model_path is None:
        args.final_model_path = f"checkpoints/bipedalwalker_final_seed{args.seed}_final.pt"
    if args.metrics_path is None:
        args.metrics_path = f"results/bipedalwalker_final_seed{args.seed}.csv"


# -----------------------------
# PPO training
# -----------------------------

def train(args) -> None:
    default_paths(args)
    set_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}")

    envs = [make_env(args.seed + 1000 * i, render=False) for i in range(args.num_envs)]
    obs = reset_envs(envs, args.seed)
    obs_shape = obs.shape[1:]
    obs_dim = int(np.prod(obs_shape))
    action_dim = int(np.prod(envs[0].action_space.shape))

    obs_rms = RunningMeanStd(obs_shape)
    obs_rms.update(obs)
    obs_norm = obs_rms.normalize(obs)

    agent = ActorCritic(obs_dim, action_dim, args.hidden_size, args.init_log_std).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    if args.resume_from is not None:
        checkpoint = torch.load(args.resume_from, map_location=device, weights_only=False)
        agent.load_state_dict(checkpoint["agent"])
        obs_rms.load_state_dict(checkpoint["obs_rms"])
        print(f"Resumed agent and obs_rms from: {args.resume_from}")
        print("Optimizer is newly initialized for fine-tuning.")

    rollout_steps = args.rollout_steps
    batch_size = args.num_envs * rollout_steps
    minibatch_size = batch_size // args.num_minibatches
    num_updates = args.total_timesteps // batch_size
    if num_updates < 1:
        raise ValueError("total_timesteps must be at least num_envs * rollout_steps.")

    obs_buf = torch.zeros((rollout_steps, args.num_envs, obs_dim), dtype=torch.float32, device=device)
    actions_buf = torch.zeros((rollout_steps, args.num_envs, action_dim), dtype=torch.float32, device=device)
    logprobs_buf = torch.zeros((rollout_steps, args.num_envs), dtype=torch.float32, device=device)
    rewards_buf = torch.zeros((rollout_steps, args.num_envs), dtype=torch.float32, device=device)
    dones_buf = torch.zeros((rollout_steps, args.num_envs), dtype=torch.float32, device=device)
    values_buf = torch.zeros((rollout_steps, args.num_envs), dtype=torch.float32, device=device)

    next_done = np.zeros(args.num_envs, dtype=np.float32)
    current_returns = np.zeros(args.num_envs, dtype=np.float32)
    current_lengths = np.zeros(args.num_envs, dtype=np.int32)
    recent_returns: deque[float] = deque(maxlen=args.score_window)

    best_mean = -float("inf")
    global_step = 0
    start_time = time.time()

    print(
        f"Training PPO on BipedalWalker-v3 | envs={args.num_envs}, rollout={rollout_steps}, "
        f"batch={batch_size}, minibatch={minibatch_size}, updates={num_updates}"
    )
    print(f"Best checkpoint: {args.model_path}")

    last_status = TrainStatus(0, 0, -999.0, -999.0, best_mean, 0.0, 0.0, 0.0, 0.0, 0.0, args.learning_rate)

    for update in range(1, num_updates + 1):
        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        for step in range(rollout_steps):
            global_step += args.num_envs
            obs_t = torch.as_tensor(obs_norm.reshape(args.num_envs, obs_dim), dtype=torch.float32, device=device)
            done_t = torch.as_tensor(next_done, dtype=torch.float32, device=device)
            obs_buf[step] = obs_t
            dones_buf[step] = done_t

            with torch.no_grad():
                action_t, logprob_t, _, value_t = agent.action_and_value(obs_t)
            actions_buf[step] = action_t
            logprobs_buf[step] = logprob_t
            values_buf[step] = value_t

            action_np = action_t.cpu().numpy()
            new_obs = np.zeros_like(obs, dtype=np.float32)
            reward_np = np.zeros(args.num_envs, dtype=np.float32)
            done_np = np.zeros(args.num_envs, dtype=np.float32)

            for env_idx, env in enumerate(envs):
                next_obs, reward, terminated, truncated, _info = env.step(action_np[env_idx])
                done = bool(terminated or truncated)
                reward_np[env_idx] = float(reward)
                # Treat time-limit truncation as done for stable vector rollout bookkeeping.
                done_np[env_idx] = 1.0 if done else 0.0

                current_returns[env_idx] += float(reward)
                current_lengths[env_idx] += 1

                if done:
                    recent_returns.append(float(current_returns[env_idx]))
                    current_returns[env_idx] = 0.0
                    current_lengths[env_idx] = 0
                    reset_obs, _ = env.reset()
                    new_obs[env_idx] = reset_obs.astype(np.float32)
                else:
                    new_obs[env_idx] = next_obs.astype(np.float32)

            rewards_buf[step] = torch.as_tensor(reward_np, dtype=torch.float32, device=device)
            obs = new_obs
            obs_rms.update(obs)
            obs_norm = obs_rms.normalize(obs)
            next_done = done_np

        with torch.no_grad():
            next_obs_t = torch.as_tensor(obs_norm.reshape(args.num_envs, obs_dim), dtype=torch.float32, device=device)
            next_value = agent.value(next_obs_t)

            advantages = torch.zeros_like(rewards_buf, device=device)
            lastgaelam = torch.zeros(args.num_envs, dtype=torch.float32, device=device)
            for t in reversed(range(rollout_steps)):
                if t == rollout_steps - 1:
                    next_nonterminal = 1.0 - torch.as_tensor(next_done, dtype=torch.float32, device=device)
                    next_values = next_value
                else:
                    next_nonterminal = 1.0 - dones_buf[t + 1]
                    next_values = values_buf[t + 1]
                delta = rewards_buf[t] + args.gamma * next_values * next_nonterminal - values_buf[t]
                lastgaelam = delta + args.gamma * args.gae_lambda * next_nonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + values_buf

        b_obs = obs_buf.reshape(batch_size, obs_dim)
        b_actions = actions_buf.reshape(batch_size, action_dim)
        b_old_logprobs = logprobs_buf.reshape(batch_size)
        b_advantages = advantages.reshape(batch_size)
        b_returns = returns.reshape(batch_size)
        b_values = values_buf.reshape(batch_size)

        if args.norm_adv:
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        indices = np.arange(batch_size)
        last_loss = 0.0
        last_policy_loss = 0.0
        last_value_loss = 0.0
        last_entropy = 0.0
        last_kl = 0.0

        for epoch in range(args.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, minibatch_size):
                mb_idx = indices[start : start + minibatch_size]
                _, new_logprob, entropy, new_value = agent.action_and_value(b_obs[mb_idx], b_actions[mb_idx])
                logratio = new_logprob - b_old_logprobs[mb_idx]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    last_kl = float(approx_kl.item())

                mb_adv = b_advantages[mb_idx]
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()

                new_value = new_value.view(-1)
                if args.clip_value_loss:
                    v_loss_unclipped = (new_value - b_returns[mb_idx]).pow(2)
                    v_clipped = b_values[mb_idx] + torch.clamp(new_value - b_values[mb_idx], -args.clip_coef, args.clip_coef)
                    v_loss_clipped = (v_clipped - b_returns[mb_idx]).pow(2)
                    value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    value_loss = 0.5 * (new_value - b_returns[mb_idx]).pow(2).mean()

                entropy_loss = entropy.mean()
                loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

                last_loss = float(loss.item())
                last_policy_loss = float(policy_loss.item())
                last_value_loss = float(value_loss.item())
                last_entropy = float(entropy_loss.item())

            if args.target_kl > 0.0 and last_kl > args.target_kl:
                break

        last_return = float(recent_returns[-1]) if recent_returns else -999.0
        mean_return = float(np.mean(recent_returns)) if recent_returns else -999.0
        lr_now = float(optimizer.param_groups[0]["lr"])

        improved = len(recent_returns) >= args.min_episodes_before_save and mean_return > best_mean
        if improved:
            best_mean = mean_return

        last_status = TrainStatus(
            update=update,
            global_step=global_step,
            last_return=last_return,
            mean_return_20=mean_return,
            best_mean_return_20=best_mean,
            loss=last_loss,
            policy_loss=last_policy_loss,
            value_loss=last_value_loss,
            entropy=last_entropy,
            approx_kl=last_kl,
            learning_rate=lr_now,
        )

        if improved:
            save_checkpoint(args.model_path, agent, obs_rms, optimizer, args, last_status)

        row = last_status.__dict__.copy()
        row["episodes_seen"] = len(recent_returns)
        row["success_hint"] = int(mean_return >= 300.0)
        write_csv_row(args.metrics_path, row)

        if update == 1 or update % args.print_every == 0 or improved or update == num_updates:
            elapsed = max(time.time() - start_time, 1e-6)
            sps = int(global_step / elapsed)
            saved = " | BEST SAVED" if improved else ""
            success = " | SUCCESS-HINT" if mean_return >= 300.0 else ""
            print(
                f"Update {update:4d}/{num_updates} | step {global_step:8d} | "
                f"last {last_return:8.2f} | mean{args.score_window} {mean_return:8.2f} | "
                f"best {best_mean:8.2f} | loss {last_loss:8.3f} | "
                f"KL {last_kl:7.5f} | ent {last_entropy:6.3f} | SPS {sps:5d}{success}{saved}"
            )

    save_checkpoint(args.final_model_path, agent, obs_rms, optimizer, args, last_status)
    print(f"Training finished. Best:  {args.model_path}")
    print(f"Training finished. Final: {args.final_model_path}")
    print(f"Metrics: {args.metrics_path}")
    close_envs(envs)


# -----------------------------
# Evaluation
# -----------------------------

def test(args) -> None:
    default_paths(args)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)

    env = make_env(args.seed, render=args.render)
    obs_shape = env.observation_space.shape
    obs_dim = int(np.prod(obs_shape))
    action_dim = int(np.prod(env.action_space.shape))

    obs_rms = RunningMeanStd(obs_shape)
    obs_rms.load_state_dict(checkpoint["obs_rms"])

    hidden_size = checkpoint.get("args", {}).get("hidden_size", args.hidden_size)
    init_log_std = checkpoint.get("args", {}).get("init_log_std", args.init_log_std)
    agent = ActorCritic(obs_dim, action_dim, hidden_size=hidden_size, init_log_std=init_log_std).to(device)
    agent.load_state_dict(checkpoint["agent"])
    agent.eval()

    print(f"Loaded: {args.model_path}")
    print("Success rule: episode reward >= 300")

    rewards: list[float] = []
    successes: list[bool] = []
    for episode in range(1, args.test_episodes + 1):
        obs, _ = env.reset(seed=args.seed + episode)
        episode_return = 0.0
        for _step in range(args.max_steps):
            obs_norm = obs_rms.normalize(np.asarray(obs, dtype=np.float32)[None, :])
            obs_t = torch.as_tensor(obs_norm.reshape(1, obs_dim), dtype=torch.float32, device=device)
            with torch.no_grad():
                action = agent.deterministic_action(obs_t).cpu().numpy()[0]
            obs, reward, terminated, truncated, _info = env.step(action)
            episode_return += float(reward)
            if terminated or truncated:
                break
        success = episode_return >= 300.0
        rewards.append(episode_return)
        successes.append(success)
        print(f"Test episode {episode:3d} | Reward {episode_return:9.2f} | Success {int(success)}")

    print(
        f"Mean {np.mean(rewards):.2f} | Std {np.std(rewards):.2f} | "
        f"Min {np.min(rewards):.2f} | Max {np.max(rewards):.2f} | "
        f"Success rate {100.0 * np.mean(successes):.2f}%"
    )
    env.close()


# -----------------------------
# CLI
# -----------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Final PPO trainer for EL5001 BipedalWalker challenge")
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--torch_threads", type=int, default=1)

    # Training scale. For the 7-hour deadline, 0.8M~1.5M timesteps is the realistic first target.
    parser.add_argument("--total_timesteps", type=int, default=1_200_000)
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--rollout_steps", type=int, default=1024)
    parser.add_argument("--num_minibatches", type=int, default=32)
    parser.add_argument("--update_epochs", type=int, default=10)

    # PPO hyperparameters.
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--anneal_lr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_coef", type=float, default=0.2)
    parser.add_argument("--entropy_coef", type=float, default=0.001)
    parser.add_argument("--value_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--target_kl", type=float, default=0.03)
    parser.add_argument("--norm_adv", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clip_value_loss", action=argparse.BooleanOptionalAction, default=True)

    # Network.
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--init_log_std", type=float, default=-0.5)

    # Logging and model paths.
    parser.add_argument("--score_window", type=int, default=20)
    parser.add_argument("--min_episodes_before_save", type=int, default=5)
    parser.add_argument("--print_every", type=int, default=5)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--final_model_path", type=str, default=None)
    parser.add_argument("--metrics_path", type=str, default=None)
    parser.add_argument("--resume_from", type=str, default=None)

    # Evaluation.
    parser.add_argument("--test_episodes", type=int, default=30)
    parser.add_argument("--max_steps", type=int, default=1600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        train(args)
    else:
        test(args)


if __name__ == "__main__":
    main()
