"""Random network distillation of next observations against a frozen target."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from rltv.curiosity import RewardScale
from rltv.dqn import DQNAgent


@dataclass(frozen=True)
class RNDConfig:
    beta: float = 0.01
    feature_size: int = 32
    hidden_size: int = 128
    learning_rate: float = 0.0003
    scale_floor: float = 0.0001
    reward_clip: float = 5.0
    gradient_clip: float = 10.0

    def __post_init__(self):
        for name in ("feature_size", "hidden_size", "learning_rate", "scale_floor",
                     "reward_clip", "gradient_clip"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError("beta must be finite and nonnegative")


class RND(nn.Module):
    """MSE between a trainable predictor and an independent frozen random target.

    The full next observation is the input. Target output is deterministic for
    any given observation, even if the environment's transitions are stochastic.
    """

    def __init__(self, observation_size, config=None, seed=0):
        super().__init__()
        self.config = config or RNDConfig()
        c = self.config
        target_seed, predictor_seed = [int(s.generate_state(1)[0])
                                       for s in np.random.SeedSequence(seed).spawn(2)]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(target_seed)
            self.target = nn.Sequential(nn.Linear(observation_size, c.hidden_size), nn.ReLU(),
                                        nn.Linear(c.hidden_size, c.feature_size))
            torch.manual_seed(predictor_seed)
            self.predictor = nn.Sequential(nn.Linear(observation_size, c.hidden_size), nn.ReLU(),
                nn.Linear(c.hidden_size, c.hidden_size), nn.ReLU(), nn.Linear(c.hidden_size, c.feature_size))
        self.target.requires_grad_(False)
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=c.learning_rate)

    def train(self, mode=True):
        super().train(mode)
        self.target.eval()
        return self

    def quantities(self, next_observations):
        with torch.no_grad():
            targets = self.target(next_observations)
        predictions = self.predictor(next_observations)
        errors = (predictions - targets).square().mean(dim=-1)
        return errors, targets, predictions

    @torch.no_grad()
    def bonus(self, next_observation):
        errors, _, _ = self.quantities(torch.from_numpy(next_observation).unsqueeze(0))
        return float(errors.item())

    def update(self, next_observations):
        errors, targets, predictions = self.quantities(next_observations)
        loss = errors.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("RND loss is not finite")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.predictor.parameters(), self.config.gradient_clip,
                                 error_if_nonfinite=True)
        self.optimizer.step()
        return {"rnd_loss": float(loss.detach()),
                "rnd_target_variance": float(targets.var(dim=0, unbiased=False).mean()),
                "rnd_prediction_variance": float(predictions.detach().var(dim=0, unbiased=False).mean())}


class RNDDQNAgent(DQNAgent):
    def __init__(self, observation_size, actions, config=None, seed=0, rnd_config=None):
        super().__init__(observation_size, actions, config, seed)
        self.rnd_seed = int(np.random.SeedSequence(seed).spawn(4)[3].generate_state(1)[0])
        self.rnd = RND(observation_size, rnd_config, self.rnd_seed)
        c = self.rnd.config
        self.reward_scale = RewardScale(c.scale_floor, c.reward_clip)

    def collection_bonus(self, observation, action, next_observation):
        raw = self.rnd.bonus(next_observation)
        scaled, scale, clipped = self.reward_scale.transform(raw)
        return {"raw": raw, "scaled": scaled, "scale": scale, "clipped": clipped,
                "weighted": self.rnd.config.beta * scaled}

    def _update_auxiliary(self, observations, actions, next_observations):
        return self.rnd.update(next_observations)
