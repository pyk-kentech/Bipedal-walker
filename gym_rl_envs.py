"""
EL5001 Reinforcement Learning
Environment helpers for the Gymnasium deep reinforcement learning lab.

The lab intentionally exposes a small set of named environments so that
students can run the same algorithm with different observation spaces.

Optional dependencies:
    - LunarLander and BipedalWalker: pip install "gymnasium[box2d]"
    - Atari:       pip install "gymnasium[atari,accept-rom-license]" ale-py
"""

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np


@dataclass(frozen=True)
class EnvSpec:
    """Metadata needed to construct a neural network for an environment."""

    name: str
    observation_kind: str
    observation_shape: tuple[int, ...]
    action_kind: str
    action_dim: int
    action_low: tuple[float, ...] | None = None
    action_high: tuple[float, ...] | None = None


ENV_IDS = {
    "cartpole": "CartPole-v1",
    "mountaincar": "MountainCar-v0",
    "lunarlander": "LunarLander-v3",
    "pendulum": "Pendulum-v1",
    "mountaincarcontinuous": "MountainCarContinuous-v0",
    "lunarlandercontinuous": "LunarLander-v3",
    "bipedalwalker": "BipedalWalker-v3",
    "pong": "ALE/Pong-v5",
    "breakout": "ALE/Breakout-v5",
}


SUCCESS_RULES = {
    "cartpole": "episode reward >= 500",
    "mountaincar": "final car position >= 0.5",
    "mountaincarcontinuous": "final car position >= 0.45",
    "lunarlander": "episode reward >= 200",
    "lunarlandercontinuous": "episode reward >= 200",
    "bipedalwalker": "episode reward >= 300",
    # Pendulum has no terminal success event. This is a lab-specific score rule.
    "pendulum": "episode reward >= -200 (lab-defined)",
    # Atari scores need game-specific evaluation protocols, so the lab leaves
    # them undefined instead of reporting a misleading success percentage.
    "atari": "N/A",
    "pong": "N/A",
    "breakout": "N/A",
}


def is_success(name: str, final_state: np.ndarray, episode_return: float) -> bool | None:
    """
    Evaluate one test episode using the lab's environment-specific rule.

    Return None when a single binary success rule is not defined. Atari games
    are reported with raw scores because their evaluation depends on the game.
    """
    name = name.lower()
    if name == "cartpole":
        return episode_return >= 500.0
    if name == "mountaincar":
        return bool(final_state[0] >= 0.5)
    if name == "mountaincarcontinuous":
        return bool(final_state[0] >= 0.45)
    if name in {"lunarlander", "lunarlandercontinuous"}:
        return episode_return >= 200.0
    if name == "bipedalwalker":
        return episode_return >= 300.0
    if name == "pendulum":
        return episode_return >= -200.0
    if name in {"atari", "pong", "breakout"}:
        return None
    raise ValueError(f"No success rule registered for environment: {name}")


def _make_atari_env(env_id: str, render_mode: str | None) -> gym.Env:
    """Create a standard 84 x 84 grayscale Atari environment with four frames."""
    try:
        import ale_py
    except ImportError as exc:
        raise ImportError(
            "Atari requires ale-py and the Atari Gymnasium extras. "
            'Install them with: pip install "gymnasium[atari,accept-rom-license]" ale-py'
        ) from exc

    gym.register_envs(ale_py)
    env = gym.make(env_id, render_mode=render_mode, frameskip=1)

    # AtariPreprocessing performs frame skipping, max pooling, grayscale
    # conversion, and resizing. FrameStackObservation adds motion information.
    from gymnasium.wrappers import AtariPreprocessing

    env = AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        terminal_on_life_loss=False,
        grayscale_obs=True,
        grayscale_newaxis=False,
        scale_obs=False,
    )

    try:
        from gymnasium.wrappers import FrameStackObservation

        env = FrameStackObservation(env, stack_size=4)
    except ImportError:
        # Older Gymnasium releases used the FrameStack class.
        from gymnasium.wrappers import FrameStack

        env = FrameStack(env, num_stack=4)
    return env


def make_env(name: str, render: bool = False) -> gym.Env:
    """Create one of the environments used in the lab."""
    name = name.lower()
    if name == "atari":
        # "atari" is a convenient alias for the Pong example.
        name = "pong"
    if name not in ENV_IDS:
        raise ValueError(f"Unknown environment: {name}. Choose from {sorted(ENV_IDS)}.")

    render_mode = "human" if render else None
    if name in {"pong", "breakout"}:
        return _make_atari_env(ENV_IDS[name], render_mode)

    try:
        options = {"continuous": True} if name == "lunarlandercontinuous" else {}
        return gym.make(ENV_IDS[name], render_mode=render_mode, **options)
    except gym.error.DependencyNotInstalled as exc:
        if name in {"lunarlander", "lunarlandercontinuous", "bipedalwalker"}:
            raise ImportError(
                'This environment requires Box2D. Install it with: pip install "gymnasium[box2d]"'
            ) from exc
        raise


def preprocess_observation(observation: Any) -> np.ndarray:
    """
    Convert vector observations to float32 and retain compact image bytes.

    Atari observations have shape (4, 84, 84). Classic-control environments
    return one-dimensional vectors. Images remain uint8 while stored in replay
    memory and are scaled to [0, 1] only when they enter the CNN.
    """
    array = np.asarray(observation)
    if array.ndim >= 2:
        return array.astype(np.uint8)
    return array.astype(np.float32)


def inspect_env(env: gym.Env, name: str, seed: int) -> tuple[EnvSpec, np.ndarray]:
    """Reset an environment once and return network-construction metadata."""
    observation, _ = env.reset(seed=seed)
    state = preprocess_observation(observation)
    observation_kind = "image" if state.ndim >= 2 else "vector"
    if isinstance(env.action_space, gym.spaces.Discrete):
        action_kind = "discrete"
        action_dim = int(env.action_space.n)
        action_low = None
        action_high = None
    elif isinstance(env.action_space, gym.spaces.Box):
        action_kind = "continuous"
        action_dim = int(np.prod(env.action_space.shape))
        action_low = tuple(float(x) for x in env.action_space.low.reshape(-1))
        action_high = tuple(float(x) for x in env.action_space.high.reshape(-1))
    else:
        raise ValueError("This teaching lab supports Discrete and Box action spaces only.")

    spec = EnvSpec(
        name=name,
        observation_kind=observation_kind,
        observation_shape=tuple(state.shape),
        action_kind=action_kind,
        action_dim=action_dim,
        action_low=action_low,
        action_high=action_high,
    )
    return spec, state
