"""Inverse-dynamics features and action-conditioned forward prediction for ICM."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rltv.dqn import DQNAgent


@dataclass(frozen=True)
class ICMConfig:
    beta: float = 0.01
    feature_size: int = 32
    hidden_size: int = 128
    learning_rate: float = 0.0003
    forward_weight: float = 0.2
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
        if not 0 < self.forward_weight < 1:
            raise ValueError("forward_weight must lie strictly between zero and one")


class RewardScale:
    """Cumulative uncentered RMS, including the current collection-time bonus."""

    def __init__(self, floor, clip):
        self.floor, self.clip = floor, clip
        self.count = 0
        self.sum_squares = 0.0

    def transform(self, raw):
        if not math.isfinite(raw) or raw < 0:
            raise FloatingPointError("Intrinsic reward must be finite and nonnegative")
        self.count += 1
        self.sum_squares += raw * raw
        scale = max(math.sqrt(self.sum_squares / self.count), self.floor)
        normalized = raw / scale
        return min(normalized, self.clip), scale, normalized > self.clip


class ICM(nn.Module):
    """The inverse loss trains features; the forward loss trains only the predictor.

    Detaching both forward-model feature inputs and targets prevents its objective
    from collapsing the representation. All observation components remain visible.
    The bonus is half the mean squared feature error (averaged over features).
    """

    def __init__(self, observation_size, actions, config=None, seed=0):
        super().__init__()
        self.config = config or ICMConfig()
        self.actions = actions
        c = self.config
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.encoder = nn.Sequential(nn.Linear(observation_size, c.hidden_size), nn.ReLU(),
                                         nn.Linear(c.hidden_size, c.feature_size))
            self.inverse = nn.Sequential(nn.Linear(2 * c.feature_size, c.hidden_size), nn.ReLU(),
                                         nn.Linear(c.hidden_size, actions))
            self.forward_model = nn.Sequential(nn.Linear(c.feature_size + actions, c.hidden_size),
                                               nn.ReLU(), nn.Linear(c.hidden_size, c.feature_size))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=c.learning_rate)

    def quantities(self, observations, actions, next_observations):
        features, next_features = self.encoder(observations), self.encoder(next_observations)
        logits = self.inverse(torch.cat((features, next_features), dim=-1))
        inputs = torch.cat((features.detach(), F.one_hot(actions, self.actions).float()), dim=-1)
        predicted = self.forward_model(inputs)
        errors = 0.5 * (predicted - next_features.detach()).square().mean(dim=-1)
        return errors, logits, features, next_features

    @torch.no_grad()
    def bonus(self, observation, action, next_observation):
        errors, _, _, _ = self.quantities(torch.from_numpy(observation).unsqueeze(0),
            torch.tensor([action], dtype=torch.long), torch.from_numpy(next_observation).unsqueeze(0))
        return float(errors.item())

    def update(self, observations, actions, next_observations):
        errors, logits, features, next_features = self.quantities(observations, actions, next_observations)
        inverse_loss = F.cross_entropy(logits, actions)
        forward_loss = errors.mean()
        weight = self.config.forward_weight
        loss = (1 - weight) * inverse_loss + weight * forward_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("ICM loss is not finite")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.config.gradient_clip, error_if_nonfinite=True)
        self.optimizer.step()
        return {"icm_forward_loss": float(forward_loss.detach()),
                "icm_inverse_loss": float(inverse_loss.detach()),
                "icm_inverse_accuracy": float((logits.argmax(dim=-1) == actions).float().mean()),
                "icm_feature_variance": float(torch.cat((features, next_features)).detach().var(dim=0, unbiased=False).mean())}


class ICMDQNAgent(DQNAgent):
    def __init__(self, observation_size, actions, config=None, seed=0, icm_config=None):
        super().__init__(observation_size, actions, config, seed)
        # A fourth independent stream leaves the original three DQN streams unchanged.
        icm_seed = int(np.random.SeedSequence(seed).spawn(4)[3].generate_state(1)[0])
        self.icm_seed = icm_seed
        self.icm = ICM(observation_size, actions, icm_config, icm_seed)
        c = self.icm.config
        self.reward_scale = RewardScale(c.scale_floor, c.reward_clip)

    def collection_bonus(self, observation, action, next_observation):
        raw = self.icm.bonus(observation, action, next_observation)
        scaled, scale, clipped = self.reward_scale.transform(raw)
        return {"raw": raw, "scaled": scaled, "scale": scale, "clipped": clipped,
                "weighted": self.icm.config.beta * scaled}

    def _update_auxiliary(self, observations, actions, next_observations):
        return self.icm.update(observations, actions, next_observations)
