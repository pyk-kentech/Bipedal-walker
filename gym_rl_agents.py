"""
EL5001 Reinforcement Learning
Neural agents for discrete-action and continuous-action Gymnasium environments.

This module contains compact teaching implementations of:
    - DQN: off-policy value-based learning with replay memory
    - REINFORCE: Monte Carlo policy gradient
    - A2C: advantage actor-critic with one-step TD targets
    - PPO: clipped policy optimization with generalized advantage estimation

The implementations share network builders and checkpoint helpers so students
can focus on the differences between the update rules.
"""

from __future__ import annotations

import os
import random
from collections import deque, namedtuple
from dataclasses import dataclass
from itertools import product
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from gym_rl_envs import EnvSpec


Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done"])


def states_to_tensor(states: Iterable[np.ndarray], device: torch.device) -> torch.Tensor:
    """Convert a list or array of observations into a float tensor."""
    return torch.as_tensor(np.asarray(states), dtype=torch.float32, device=device)


class ReplayBuffer:
    """Fixed-size replay memory used by DQN to reuse old transitions."""

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Transition:
        return Transition(*zip(*random.sample(self.buffer, batch_size)))

    def __len__(self) -> int:
        return len(self.buffer)


class MLPEncoder(nn.Module):
    """Feature extractor for vector observations."""

    def __init__(self, input_dim: int, output_dim: int = 128):
        super().__init__()
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AtariEncoder(nn.Module):
    """Feature extractor following the convolutional architecture from DQN."""

    def __init__(self, input_shape: tuple[int, ...], output_dim: int = 512):
        super().__init__()
        channels, height, width = input_shape
        self.output_dim = output_dim
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            conv_dim = self.conv(torch.zeros(1, channels, height, width)).shape[1]
        self.fc = nn.Sequential(nn.Linear(conv_dim, output_dim), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize here so Atari replay memory can store compact uint8 frames.
        return self.fc(self.conv(x / 255.0))


def build_encoder(spec: EnvSpec) -> nn.Module:
    """Choose an MLP for vectors and a CNN for Atari-style images."""
    if spec.observation_kind == "vector":
        return MLPEncoder(spec.observation_shape[0])
    if spec.observation_kind == "image":
        return AtariEncoder(spec.observation_shape)
    raise ValueError(f"Unsupported observation kind: {spec.observation_kind}")


class QNetwork(nn.Module):
    """Q-network mapping a state to one action value per discrete action."""

    def __init__(self, spec: EnvSpec, output_dim: int | None = None):
        super().__init__()
        self.encoder = build_encoder(spec)
        self.head = nn.Linear(self.encoder.output_dim, output_dim or spec.action_dim)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(states))


class ActorCriticNetwork(nn.Module):
    """Shared feature encoder with separate policy and value heads."""

    def __init__(self, spec: EnvSpec):
        super().__init__()
        self.encoder = build_encoder(spec)
        self.actor = nn.Linear(self.encoder.output_dim, spec.action_dim)
        self.critic = nn.Linear(self.encoder.output_dim, 1)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(states)
        return self.actor(features), self.critic(features).squeeze(-1)

    def distribution_and_value(self, states: torch.Tensor):
        logits, values = self(states)
        return torch.distributions.Categorical(logits=logits), values


class ContinuousActorCriticNetwork(nn.Module):
    """Gaussian actor and value critic used by continuous A2C and PPO."""

    def __init__(self, spec: EnvSpec):
        super().__init__()
        self.policy = GaussianPolicy(spec)
        self.value_encoder = MLPEncoder(spec.observation_shape[0])
        self.value_head = nn.Linear(self.value_encoder.output_dim, 1)

    def value(self, states: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.value_encoder(states)).squeeze(-1)


class PolicyNetwork(nn.Module):
    """Stochastic policy used by REINFORCE."""

    def __init__(self, spec: EnvSpec):
        super().__init__()
        self.encoder = build_encoder(spec)
        self.head = nn.Linear(self.encoder.output_dim, spec.action_dim)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(states))


class BaseAgent:
    """Small common interface used by the experiment script."""

    def __init__(self, spec: EnvSpec, device: torch.device, gamma: float, lr: float):
        self.spec = spec
        self.device = device
        self.gamma = gamma
        self.lr = lr

    def act(self, state: np.ndarray, explore: bool = True):
        raise NotImplementedError

    def save(self, path: str, metadata: dict) -> None:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save({"agent": self.state_dict(), "metadata": metadata}, path)

    def load(self, path: str) -> dict:
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint["agent"])
        return checkpoint.get("metadata", {})

    def state_dict(self) -> dict:
        raise NotImplementedError

    def load_state_dict(self, state: dict) -> None:
        raise NotImplementedError


class DQNAgent(BaseAgent):
    """
    Deep Q-Network agent.

    The target network changes slowly, which makes the bootstrapped TD target
    more stable. Replay memory reduces correlation between consecutive samples.
    """

    def __init__(self, spec, device, gamma=0.99, lr=1e-3, tau=0.005, action_bins=5):
        super().__init__(spec, device, gamma, lr)
        self.tau = tau
        self.quantized_actions = None
        if spec.action_kind == "continuous":
            if action_bins < 2:
                raise ValueError("--action_bins must be at least 2.")
            axes = [
                np.linspace(low, high, action_bins, dtype=np.float32)
                for low, high in zip(spec.action_low, spec.action_high)
            ]
            self.quantized_actions = np.asarray(list(product(*axes)), dtype=np.float32)
            if len(self.quantized_actions) > 10000:
                raise ValueError(
                    "DQN quantization produced more than 10,000 action combinations. "
                    "Reduce --action_bins or use a policy-gradient algorithm."
                )
        q_action_dim = len(self.quantized_actions) if self.quantized_actions is not None else spec.action_dim
        self.q_net = QNetwork(spec, output_dim=q_action_dim).to(device)
        self.target_net = QNetwork(spec, output_dim=q_action_dim).to(device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)

    def act(self, state, explore=True, epsilon=0.0):
        if explore and random.random() < epsilon:
            action_index = random.randrange(self.q_net.head.out_features)
        else:
            state_tensor = states_to_tensor([state], self.device)
            with torch.no_grad():
                action_index = int(self.q_net(state_tensor).argmax(dim=1).item())
        if self.quantized_actions is not None:
            return self.quantized_actions[action_index].copy()
        return action_index

    def replay_action(self, action):
        """Convert an environment action back to the Q-network output index."""
        if self.quantized_actions is None:
            return action
        distances = np.square(self.quantized_actions - np.asarray(action)).sum(axis=1)
        return int(np.argmin(distances))

    def update(self, replay: ReplayBuffer, batch_size: int) -> float | None:
        if len(replay) < batch_size:
            return None
        batch = replay.sample(batch_size)
        states = states_to_tensor(batch.state, self.device)
        next_states = states_to_tensor(batch.next_state, self.device)
        actions = torch.as_tensor(batch.action, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(batch.reward, dtype=torch.float32, device=self.device).unsqueeze(1)
        dones = torch.as_tensor(batch.done, dtype=torch.float32, device=self.device).unsqueeze(1)

        predicted_q = self.q_net(states).gather(1, actions)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1, keepdim=True).values
            target_q = rewards + self.gamma * (1.0 - dones) * next_q
        loss = F.smooth_l1_loss(predicted_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()
        self._soft_update_target()
        return float(loss.item())

    def _soft_update_target(self) -> None:
        for target_param, online_param in zip(self.target_net.parameters(), self.q_net.parameters()):
            target_param.data.copy_(self.tau * online_param.data + (1.0 - self.tau) * target_param.data)

    def state_dict(self):
        return {"q_net": self.q_net.state_dict(), "target_net": self.target_net.state_dict()}

    def load_state_dict(self, state):
        self.q_net.load_state_dict(state["q_net"])
        self.target_net.load_state_dict(state["target_net"])


class GaussianPolicy(nn.Module):
    """
    Gaussian policy with tanh squashing and action-range rescaling.

    Tanh keeps samples bounded. Rescaling maps the normalized [-1, 1] values
    to the action limits declared by each Gymnasium environment.
    """

    def __init__(self, spec: EnvSpec):
        super().__init__()
        self.encoder = MLPEncoder(spec.observation_shape[0], output_dim=256)
        self.mean = nn.Linear(256, spec.action_dim)
        self.log_std = nn.Linear(256, spec.action_dim)
        action_low = torch.tensor(spec.action_low, dtype=torch.float32)
        action_high = torch.tensor(spec.action_high, dtype=torch.float32)
        self.register_buffer("action_scale", (action_high - action_low) / 2.0)
        self.register_buffer("action_bias", (action_high + action_low) / 2.0)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(states)
        mean = self.mean(features)
        # Constraining standard deviation avoids numerically extreme samples.
        log_std = torch.clamp(self.log_std(features), min=-20.0, max=2.0)
        return mean, log_std

    def sample(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self(states)
        distribution = torch.distributions.Normal(mean, log_std.exp())
        raw_actions = distribution.rsample()
        normalized_actions = torch.tanh(raw_actions)
        actions = normalized_actions * self.action_scale + self.action_bias
        correction = torch.log(self.action_scale * (1.0 - normalized_actions.pow(2)) + 1e-6)
        log_probs = (distribution.log_prob(raw_actions) - correction).sum(dim=1, keepdim=True)
        return actions, log_probs

    def log_prob(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Recompute log probabilities for bounded actions stored in a rollout."""
        mean, log_std = self(states)
        distribution = torch.distributions.Normal(mean, log_std.exp())
        normalized_actions = (actions - self.action_bias) / self.action_scale
        normalized_actions = torch.clamp(normalized_actions, -0.999999, 0.999999)
        raw_actions = torch.atanh(normalized_actions)
        correction = torch.log(self.action_scale * (1.0 - normalized_actions.pow(2)) + 1e-6)
        return (distribution.log_prob(raw_actions) - correction).sum(dim=1)

    def deterministic(self, states: torch.Tensor) -> torch.Tensor:
        mean, _ = self(states)
        return torch.tanh(mean) * self.action_scale + self.action_bias


@dataclass
class Rollout:
    """One episode of on-policy experience."""

    states: list[np.ndarray]
    actions: list[int | np.ndarray]
    rewards: list[float]
    dones: list[float]
    log_probs: list[float]
    values: list[float]
    next_value: float = 0.0


class REINFORCEAgent(BaseAgent):
    """Monte Carlo policy gradient agent updated after complete episodes."""

    def __init__(self, spec, device, gamma=0.99, lr=1e-3, entropy_coef=0.0):
        super().__init__(spec, device, gamma, lr)
        self.entropy_coef = entropy_coef
        self.policy = (
            PolicyNetwork(spec) if spec.action_kind == "discrete" else GaussianPolicy(spec)
        ).to(device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

    def act(self, state, explore=True):
        state_tensor = states_to_tensor([state], self.device)
        with torch.no_grad():
            if self.spec.action_kind == "continuous":
                action = self.policy.sample(state_tensor)[0] if explore else self.policy.deterministic(state_tensor)
                return action.squeeze(0).cpu().numpy()
            distribution = torch.distributions.Categorical(logits=self.policy(state_tensor))
            action = distribution.sample() if explore else distribution.probs.argmax(dim=1)
            return int(action.item())

    def rollout_action(self, state):
        """Sample an action and return values needed by the shared rollout."""
        state_tensor = states_to_tensor([state], self.device)
        with torch.no_grad():
            if self.spec.action_kind == "continuous":
                action, log_prob = self.policy.sample(state_tensor)
                return action.squeeze(0).cpu().numpy(), float(log_prob.item()), 0.0
            distribution = torch.distributions.Categorical(logits=self.policy(state_tensor))
            action = distribution.sample()
            return int(action.item()), float(distribution.log_prob(action).item()), 0.0

    def update(self, rollout: Rollout) -> float:
        states = states_to_tensor(rollout.states, self.device)
        returns = discounted_returns(rollout.rewards, rollout.dones, self.gamma, 0.0, self.device)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        if self.spec.action_kind == "continuous":
            actions = states_to_tensor(rollout.actions, self.device)
            log_probs = self.policy.log_prob(states, actions)
            # For squashed Gaussians, sampled negative log-probability is a
            # practical entropy estimate for this compact teaching example.
            loss = -(log_probs * returns).mean() + self.entropy_coef * log_probs.mean()
        else:
            actions = torch.as_tensor(rollout.actions, dtype=torch.long, device=self.device)
            distribution = torch.distributions.Categorical(logits=self.policy(states))
            policy_loss = -(distribution.log_prob(actions) * returns).mean()
            loss = policy_loss - self.entropy_coef * distribution.entropy().mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())

    def state_dict(self):
        return {"policy": self.policy.state_dict()}

    def load_state_dict(self, state):
        self.policy.load_state_dict(state["policy"])


class A2CAgent(BaseAgent):
    """Advantage actor-critic agent with one-step temporal-difference targets."""

    def __init__(self, spec, device, gamma=0.99, lr=1e-3, entropy_coef=0.01, value_coef=0.5):
        super().__init__(spec, device, gamma, lr)
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.network = (
            ActorCriticNetwork(spec)
            if spec.action_kind == "discrete"
            else ContinuousActorCriticNetwork(spec)
        ).to(device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)

    def act(self, state, explore=True):
        state_tensor = states_to_tensor([state], self.device)
        with torch.no_grad():
            if self.spec.action_kind == "continuous":
                action = (
                    self.network.policy.sample(state_tensor)[0]
                    if explore
                    else self.network.policy.deterministic(state_tensor)
                )
                return action.squeeze(0).cpu().numpy()
            distribution, _ = self.network.distribution_and_value(state_tensor)
            if explore:
                return int(distribution.sample().item())
            return int(distribution.probs.argmax(dim=1).item())

    def rollout_action(self, state):
        """Sample one categorical or bounded Gaussian action for a rollout."""
        state_tensor = states_to_tensor([state], self.device)
        with torch.no_grad():
            if self.spec.action_kind == "continuous":
                action, log_prob = self.network.policy.sample(state_tensor)
                value = self.network.value(state_tensor)
                return action.squeeze(0).cpu().numpy(), float(log_prob.item()), float(value.item())
            distribution, value = self.network.distribution_and_value(state_tensor)
            action = distribution.sample()
            return int(action.item()), float(distribution.log_prob(action).item()), float(value.item())

    def update(self, rollout: Rollout) -> float:
        states = states_to_tensor(rollout.states, self.device)
        rewards = torch.as_tensor(rollout.rewards, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(rollout.dones, dtype=torch.float32, device=self.device)
        if self.spec.action_kind == "continuous":
            actions = states_to_tensor(rollout.actions, self.device)
            values = self.network.value(states)
            log_probs = self.network.policy.log_prob(states, actions)
            entropy = -log_probs
        else:
            actions = torch.as_tensor(rollout.actions, dtype=torch.long, device=self.device)
            distribution, values = self.network.distribution_and_value(states)
            log_probs = distribution.log_prob(actions)
            entropy = distribution.entropy()

        # Shift values by one step and bootstrap only when an episode was truncated.
        next_values = torch.cat([values[1:].detach(), torch.tensor([rollout.next_value], device=self.device)])
        td_targets = rewards + self.gamma * (1.0 - dones) * next_values
        advantages = td_targets - values
        actor_loss = -(log_probs * advantages.detach()).mean()
        critic_loss = advantages.pow(2).mean()
        loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * entropy.mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())

    def value(self, state) -> float:
        with torch.no_grad():
            states = states_to_tensor([state], self.device)
            if self.spec.action_kind == "continuous":
                value = self.network.value(states)
            else:
                _, value = self.network(states)
            return float(value.item())

    def state_dict(self):
        return {"network": self.network.state_dict()}

    def load_state_dict(self, state):
        self.network.load_state_dict(state["network"])


class PPOAgent(A2CAgent):
    """PPO agent using clipped policy updates and generalized advantage estimation."""

    def __init__(
        self, spec, device, gamma=0.99, lr=3e-4, entropy_coef=0.01,
        value_coef=0.5, clip_epsilon=0.2, gae_lambda=0.95, update_epochs=4,
    ):
        super().__init__(spec, device, gamma, lr, entropy_coef, value_coef)
        self.clip_epsilon = clip_epsilon
        self.gae_lambda = gae_lambda
        self.update_epochs = update_epochs

    def update(self, rollout: Rollout) -> float:
        states = states_to_tensor(rollout.states, self.device)
        actions = (
            states_to_tensor(rollout.actions, self.device)
            if self.spec.action_kind == "continuous"
            else torch.as_tensor(rollout.actions, dtype=torch.long, device=self.device)
        )
        old_log_probs = torch.as_tensor(rollout.log_probs, dtype=torch.float32, device=self.device)
        old_values = torch.as_tensor(rollout.values, dtype=torch.float32, device=self.device)
        advantages, returns = generalized_advantages(
            rollout.rewards, rollout.dones, rollout.values, rollout.next_value,
            self.gamma, self.gae_lambda, self.device,
        )
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        last_loss = torch.tensor(0.0)
        for _ in range(self.update_epochs):
            if self.spec.action_kind == "continuous":
                values = self.network.value(states)
                log_probs = self.network.policy.log_prob(states, actions)
                entropy = -log_probs
            else:
                distribution, values = self.network.distribution_and_value(states)
                log_probs = distribution.log_prob(actions)
                entropy = distribution.entropy()
            ratio = torch.exp(log_probs - old_log_probs)
            unclipped = ratio * advantages
            clipped = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
            actor_loss = -torch.min(unclipped, clipped).mean()
            critic_loss = F.mse_loss(values, returns)
            last_loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * entropy.mean()
            self.optimizer.zero_grad()
            last_loss.backward()
            nn.utils.clip_grad_norm_(self.network.parameters(), 10.0)
            self.optimizer.step()
        return float(last_loss.item())


def discounted_returns(rewards, dones, gamma, next_value, device) -> torch.Tensor:
    """Compute reward-to-go targets, optionally bootstrapping the final state."""
    result = []
    running_return = next_value
    for reward, done in zip(reversed(rewards), reversed(dones)):
        running_return = reward + gamma * running_return * (1.0 - done)
        result.append(running_return)
    return torch.as_tensor(list(reversed(result)), dtype=torch.float32, device=device)


def generalized_advantages(rewards, dones, values, next_value, gamma, gae_lambda, device):
    """Compute GAE advantages and value-function regression targets."""
    advantages = []
    gae = 0.0
    following_value = next_value
    for reward, done, value in zip(reversed(rewards), reversed(dones), reversed(values)):
        delta = reward + gamma * following_value * (1.0 - done) - value
        gae = delta + gamma * gae_lambda * (1.0 - done) * gae
        advantages.append(gae)
        following_value = value
    advantages = torch.as_tensor(list(reversed(advantages)), dtype=torch.float32, device=device)
    values = torch.as_tensor(values, dtype=torch.float32, device=device)
    return advantages, advantages + values


def create_agent(name: str, spec: EnvSpec, device: torch.device, args) -> BaseAgent:
    """Factory used by the command-line experiment runner."""
    common = {"spec": spec, "device": device, "gamma": args.gamma, "lr": args.lr}
    if name == "dqn":
        return DQNAgent(**common, tau=args.tau, action_bins=args.action_bins)
    if name == "reinforce":
        return REINFORCEAgent(**common, entropy_coef=args.entropy_coef)
    if name == "a2c":
        return A2CAgent(**common, entropy_coef=args.entropy_coef, value_coef=args.value_coef)
    if name == "ppo":
        return PPOAgent(
            **common, entropy_coef=args.entropy_coef, value_coef=args.value_coef,
            clip_epsilon=args.clip_epsilon, gae_lambda=args.gae_lambda,
            update_epochs=args.update_epochs,
        )
    raise ValueError(f"Unknown algorithm: {name}")
