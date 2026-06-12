"""
EL5001 Reinforcement Learning
Train and test discrete-action and continuous-action agents on Gymnasium environments.

Examples:
    python experiment_general.py --algorithm dqn --env cartpole --episodes 300
    python experiment_general.py --algorithm a2c --env lunarlander --episodes 1000
    python experiment_general.py --mode test --algorithm ppo --env mountaincar --render
    python experiment_general.py --algorithm dqn --env pong --episodes 500

Atari experiments are intentionally available through the same interface, but
they are substantially slower than classic-control experiments and benefit
from a CUDA-capable GPU.
"""

import argparse
import csv
import os
import random

import numpy as np
import torch

from gym_rl_agents import DQNAgent, PPOAgent, ReplayBuffer, Rollout, create_agent
from gym_rl_envs import SUCCESS_RULES, inspect_env, is_success, make_env, preprocess_observation


def set_seed(seed: int) -> None:
    """Seed the main random-number generators used by the lab."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_csv(path: str, rows: list[dict]) -> None:
    """Write dictionaries to CSV so partial training progress remains usable."""
    if not rows:
        return
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_training_plot(args) -> None:
    """Save reward and loss curves when matplotlib is available."""
    rows = getattr(args, "_training_rows", [])
    if not rows:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Plot skipped: install matplotlib to save PNG learning curves.")
        return

    episodes = [row["episode"] for row in rows]
    rewards = [row["reward"] for row in rows]
    averages = [row["average_reward"] for row in rows]
    losses = [row["average_loss"] for row in rows]
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(episodes, rewards, alpha=0.45, label="Episode reward")
    axes[0].plot(episodes, averages, linewidth=2.0, label=f"Avg{args.average_window} reward")
    axes[0].set_ylabel("Reward")
    axes[0].set_title(f"{args.algorithm.upper()} on {args.env}")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(episodes, losses, color="tab:red", label="Average loss")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    figure.tight_layout()
    directory = os.path.dirname(args.plot_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    figure.savefig(args.plot_path, dpi=150)
    plt.close(figure)
    print(f"Training curve saved: {args.plot_path}")


def collect_rollout(env, agent, max_steps: int, seed: int | None = None) -> tuple[Rollout, float]:
    """Collect one on-policy episode for REINFORCE, A2C, or PPO."""
    observation, _ = env.reset(seed=seed)
    state = preprocess_observation(observation)
    states, actions, rewards, dones, log_probs, values = [], [], [], [], [], []
    episode_return = 0.0

    for _ in range(max_steps):
        action, log_prob, estimated_value = agent.rollout_action(state)

        next_observation, reward, terminated, truncated, _ = env.step(action)
        episode_finished = terminated or truncated
        # A time limit ends data collection, but it is not a terminal MDP state.
        # Keeping the distinction allows A2C and PPO to bootstrap after timeout.
        done_for_bootstrap = terminated
        states.append(state)
        actions.append(action)
        rewards.append(float(reward))
        dones.append(float(done_for_bootstrap))
        log_probs.append(log_prob)
        values.append(estimated_value)
        episode_return += reward
        state = preprocess_observation(next_observation)
        if episode_finished:
            break

    # A time-limit truncation still has a useful value estimate for bootstrapping.
    next_value = 0.0
    if states and not dones[-1] and hasattr(agent, "value"):
        next_value = agent.value(state)
    return Rollout(states, actions, rewards, dones, log_probs, values, next_value), episode_return


def train_dqn(env, agent: DQNAgent, args) -> list[float]:
    """Train DQN one environment step at a time using replay memory."""
    replay = ReplayBuffer(args.buffer_size)
    epsilon = args.eps_start
    rewards = []
    global_step = 0

    for episode in range(1, args.episodes + 1):
        observation, _ = env.reset(seed=args.seed if episode == 1 else None)
        state = preprocess_observation(observation)
        episode_return = 0.0
        losses = []

        for _ in range(args.max_steps):
            action = agent.act(state, explore=True, epsilon=epsilon)
            next_observation, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = preprocess_observation(next_observation)
            replay.push(state, agent.replay_action(action), float(reward), next_state, float(done))
            state = next_state
            episode_return += reward
            global_step += 1
            if global_step >= args.learning_starts:
                loss = agent.update(replay, args.batch_size)
                if loss is not None:
                    losses.append(loss)
            if done:
                break

        epsilon = max(args.eps_end, epsilon * args.eps_decay)
        rewards.append(episode_return)
        report_and_save(agent, args, episode, rewards, losses, epsilon)
    return rewards


def train_on_policy(env, agent, args) -> list[float]:
    """Train one of the policy-gradient agents using complete episodes."""
    rewards = []
    for episode in range(1, args.episodes + 1):
        rollout, episode_return = collect_rollout(
            env, agent, args.max_steps, args.seed if episode == 1 else None
        )
        if not rollout.states:
            continue
        loss = agent.update(rollout)
        rewards.append(episode_return)
        report_and_save(agent, args, episode, rewards, [loss])
    return rewards


def report_and_save(agent, args, episode, rewards, losses, epsilon=None) -> None:
    """Print progress, save the best checkpoint, and persist curve data."""
    average = float(np.mean(rewards[-args.average_window:]))
    average_loss = float(np.mean(losses)) if losses else 0.0
    best = getattr(args, "_best_average", -float("inf"))
    improved = average > best
    if improved:
        args._best_average = average
        agent.save(args.save_path, {"episode": episode, "best_average_reward": average})
    args._training_rows.append(
        {
            "episode": episode,
            "reward": float(rewards[-1]),
            "average_reward": average,
            "average_loss": average_loss,
            "epsilon": "" if epsilon is None else float(epsilon),
        }
    )
    write_csv(args.metrics_path, args._training_rows)

    if episode == 1 or episode % args.print_every == 0 or episode == args.episodes:
        epsilon_text = f" | Epsilon {epsilon:.3f}" if epsilon is not None else ""
        saved_text = " | Best saved" if improved else ""
        print(
            f"Episode {episode:5d} | Reward {rewards[-1]:9.2f} | "
            f"Avg{args.average_window} {average:9.2f} | Loss {average_loss:9.4f}"
            f"{epsilon_text}{saved_text}"
        )


def test(env, agent, args) -> list[float]:
    """Load a checkpoint and evaluate a deterministic policy."""
    metadata = agent.load(args.save_path)
    print(f"Loaded checkpoint: {args.save_path}")
    print(f"Checkpoint metadata: {metadata}")
    print(f"Success rule: {SUCCESS_RULES[args.env]}")
    rewards = []
    success_results = []

    for episode in range(1, args.test_episodes + 1):
        observation, _ = env.reset(seed=args.seed + episode)
        state = preprocess_observation(observation)
        episode_return = 0.0
        for _ in range(args.max_steps):
            action = agent.act(state, explore=False)
            observation, reward, terminated, truncated, _ = env.step(action)
            state = preprocess_observation(observation)
            episode_return += reward
            if terminated or truncated:
                break
        rewards.append(episode_return)
        success = is_success(args.env, state, episode_return)
        success_results.append(success)
        success_text = "N/A" if success is None else str(int(success))
        print(f"Test episode {episode:3d} | Reward {episode_return:9.2f} | Success {success_text}")

    print(
        f"Mean {np.mean(rewards):.2f} | Std {np.std(rewards):.2f} | "
        f"Min {np.min(rewards):.2f} | Max {np.max(rewards):.2f}"
    )
    defined_results = [success for success in success_results if success is not None]
    if defined_results:
        print(f"Success rate: {100.0 * np.mean(defined_results):.2f}%")
    else:
        print("Success rate: N/A")
    write_csv(
        args.test_metrics_path,
        [
            {
                "episode": episode,
                "reward": float(reward),
                "success": "" if success is None else int(success),
            }
            for episode, (reward, success) in enumerate(zip(rewards, success_results), 1)
        ],
    )
    print(f"Test rewards saved: {args.test_metrics_path}")
    return rewards


def apply_environment_defaults(args) -> None:
    """Adjust defaults for harder environments while preserving explicit CLI values."""
    if args.max_steps is None:
        args.max_steps = 200 if args.env == "mountaincar" else 1000
        if args.env == "pendulum":
            args.max_steps = 200
        if args.env == "bipedalwalker":
            args.max_steps = 1600
        if args.env in {"atari", "pong", "breakout"}:
            args.max_steps = 10000
    if args.lr is None:
        args.lr = 1e-4 if args.env in {"atari", "pong", "breakout"} else 1e-3
        if args.algorithm == "ppo":
            args.lr = 3e-4
    if args.env in {"atari", "pong", "breakout"} and args.algorithm == "dqn":
        # Stacked Atari observations are much larger than vector observations.
        if args.buffer_size == 50000:
            args.buffer_size = 10000
        if args.batch_size == 64:
            args.batch_size = 32
        if args.learning_starts == 1000:
            args.learning_starts = 5000
    if args.save_path is None:
        args.save_path = os.path.join("checkpoints", f"best_{args.algorithm}_{args.env}.pt")
    result_prefix = f"{args.algorithm}_{args.env}_seed{args.seed}"
    if args.metrics_path is None:
        args.metrics_path = os.path.join("results", f"{result_prefix}_train.csv")
    if args.test_metrics_path is None:
        args.test_metrics_path = os.path.join("results", f"{result_prefix}_test.csv")
    if args.plot_path is None:
        args.plot_path = os.path.join("results", f"{result_prefix}_curves.png")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--algorithm", choices=["dqn", "reinforce", "a2c", "ppo"], default="dqn")
    parser.add_argument(
        "--env", choices=[
            "cartpole", "mountaincar", "lunarlander", "atari", "pong", "breakout",
            "pendulum", "mountaincarcontinuous", "lunarlandercontinuous", "bipedalwalker",
        ],
        default="cartpole",
    )
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--test_episodes", type=int, default=10)
    parser.add_argument("--max_steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--save_path")
    parser.add_argument("--metrics_path", help="CSV path for episode-level training metrics.")
    parser.add_argument("--test_metrics_path", help="CSV path for test episode rewards.")
    parser.add_argument("--plot_path", help="PNG path for reward and loss curves.")
    parser.add_argument("--print_every", type=int, default=10)
    parser.add_argument("--average_window", type=int, default=20)

    # Shared optimization parameters.
    parser.add_argument("--lr", type=float)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--value_coef", type=float, default=0.5)

    # DQN-specific parameters.
    parser.add_argument("--buffer_size", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_starts", type=int, default=1000)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument(
        "--action_bins",
        type=int,
        default=5,
        help="DQN only: number of quantized values per continuous action dimension.",
    )
    parser.add_argument("--eps_start", type=float, default=1.0)
    parser.add_argument("--eps_end", type=float, default=0.05)
    parser.add_argument("--eps_decay", type=float, default=0.995)

    # PPO-specific parameters.
    parser.add_argument("--clip_epsilon", type=float, default=0.2)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--update_epochs", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_environment_defaults(args)
    args._training_rows = []
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    env = make_env(args.env, render=args.render)
    spec, _ = inspect_env(env, args.env, args.seed)
    print(
        f"Environment: {args.env} | Observation: {spec.observation_shape} | "
        f"Actions: {spec.action_kind} {spec.action_dim}"
    )
    agent = create_agent(args.algorithm, spec, device, args)
    if isinstance(agent, DQNAgent) and agent.quantized_actions is not None:
        print(
            f"DQN quantization: {args.action_bins} bins per dimension | "
            f"Q outputs: {len(agent.quantized_actions)}"
        )

    if args.mode == "train":
        if isinstance(agent, DQNAgent):
            train_dqn(env, agent, args)
        else:
            train_on_policy(env, agent, args)
        print(f"Training finished. Best checkpoint: {args.save_path}")
        print(f"Training metrics saved: {args.metrics_path}")
        save_training_plot(args)
    else:
        test(env, agent, args)
    env.close()


if __name__ == "__main__":
    main()
