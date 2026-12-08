"""Small DQN with independent exploration and replay generators."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class DQNConfig:
    hidden_size: int = 128
    learning_rate: float = 0.0003
    gamma: float = 0.95
    replay_capacity: int = 30_000
    batch_size: int = 64
    learning_starts: int = 1_000
    train_frequency: int = 4
    target_update_interval: int = 250
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 20_000
    gradient_clip: float = 10.0

    def __post_init__(self):
        for name in ("hidden_size", "replay_capacity", "batch_size", "train_frequency",
                     "target_update_interval", "epsilon_decay_steps"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.learning_starts < 0 or self.replay_capacity < self.batch_size:
            raise ValueError("Invalid warmup or replay capacity")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Require 0 <= epsilon_end <= epsilon_start <= 1")
        if not 0 <= self.gamma <= 1 or self.learning_rate <= 0 or self.gradient_clip <= 0:
            raise ValueError("Invalid discount, learning rate, or gradient clip")


class QNetwork(nn.Sequential):
    def __init__(self, observation_size: int, actions: int, hidden_size: int):
        super().__init__(nn.Linear(observation_size, hidden_size), nn.ReLU(),
                         nn.Linear(hidden_size, hidden_size), nn.ReLU(),
                         nn.Linear(hidden_size, actions))


class ReplayBuffer:
    def __init__(self, capacity, observation_size, rng):
        self.observations = np.empty((capacity, observation_size), dtype=np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.float32)
        self.extrinsic_rewards = np.empty(capacity, dtype=np.float32)
        self.raw_intrinsic_rewards = np.empty(capacity, dtype=np.float32)
        self.scaled_intrinsic_rewards = np.empty(capacity, dtype=np.float32)
        self.capacity = capacity
        self.rng = rng
        self.size = self.cursor = 0

    def add(self, observation, action, reward, next_observation, terminated, *,
            extrinsic_reward=None, raw_intrinsic_reward=0.0, scaled_intrinsic_reward=0.0):
        i = self.cursor
        self.observations[i] = observation
        self.next_observations[i] = next_observation
        self.actions[i] = action
        self.rewards[i] = reward
        self.terminated[i] = terminated
        self.extrinsic_rewards[i] = reward if extrinsic_reward is None else extrinsic_reward
        self.raw_intrinsic_rewards[i] = raw_intrinsic_reward
        self.scaled_intrinsic_rewards[i] = scaled_intrinsic_reward
        self.cursor = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return tuple(torch.from_numpy(array[indices]) for array in (
            self.observations, self.actions, self.rewards,
            self.next_observations, self.terminated))


def td_targets(rewards, terminated, next_values, gamma):
    """Time-limit truncation bootstraps; true goal termination does not."""
    return rewards + gamma * (1 - terminated) * next_values


class DQNAgent:
    def __init__(self, observation_size, actions, config=None, seed=0):
        self.config = config or DQNConfig()
        network_seed, exploration_seed, replay_seed = np.random.SeedSequence(seed).spawn(3)
        # Isolate initialization from the caller's global torch RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(network_seed.generate_state(1)[0]))
            self.online = QNetwork(observation_size, actions, self.config.hidden_size)
            self.target = QNetwork(observation_size, actions, self.config.hidden_size)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.config.learning_rate)
        self.exploration_rng = np.random.default_rng(exploration_seed)
        self.replay = ReplayBuffer(self.config.replay_capacity, observation_size,
                                   np.random.default_rng(replay_seed))
        self.actions = actions
        self.last_auxiliary_metrics = None

    def epsilon(self, step):
        fraction = min(max(step, 0) / self.config.epsilon_decay_steps, 1.0)
        return self.config.epsilon_start + fraction * (
            self.config.epsilon_end - self.config.epsilon_start)

    def act(self, observation, *, step=0, greedy=False):
        if not greedy and self.exploration_rng.random() < self.epsilon(step):
            return int(self.exploration_rng.integers(self.actions))
        with torch.no_grad():
            return int(self.online(torch.from_numpy(observation)).argmax().item())

    def update(self, step):
        config = self.config
        loss_value = None
        self.last_auxiliary_metrics = None
        if (step >= config.learning_starts and step % config.train_frequency == 0
                and self.replay.size >= config.batch_size):
            observations, actions, rewards, next_obs, terminated = self.replay.sample(config.batch_size)
            with torch.no_grad():
                targets = td_targets(rewards, terminated,
                                     self.target(next_obs).max(dim=1).values, config.gamma)
            predictions = self.online(observations).gather(1, actions[:, None]).squeeze(1)
            loss = nn.functional.smooth_l1_loss(predictions, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("DQN loss is not finite")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.online.parameters(), config.gradient_clip,
                                     error_if_nonfinite=True)
            self.optimizer.step()
            loss_value = float(loss.detach())
            self.last_auxiliary_metrics = self._update_auxiliary(observations, actions, next_obs)
        if step % config.target_update_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss_value

    def _update_auxiliary(self, observations, actions, next_observations):
        """Curiosity subclasses use the same sampled transitions and update schedule."""
        return None
