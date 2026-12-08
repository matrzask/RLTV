import copy
import csv
import json

import numpy as np
import pytest
import torch

from rltv.dqn import DQNAgent, DQNConfig, ReplayBuffer, td_targets
from rltv.env import GridWorldConfig
from rltv.evaluate import evaluate, load_policy
from rltv.train import TrainingConfig, train


def test_bootstrap_stops_only_on_true_termination():
    targets = td_targets(torch.tensor([1., 0.]), torch.tensor([1., 0.]),
                         torch.tensor([9., 9.]), 0.9)
    torch.testing.assert_close(targets, torch.tensor([1., 8.1]))


def test_replay_preserves_final_observation_and_wraps():
    replay = ReplayBuffer(2, 1, np.random.default_rng(1))
    observation = np.array([0], dtype=np.float32)
    for i in range(3):
        observation[0] = i
        replay.add(observation, i, i, observation + 1, i == 2)
    observation[0] = 99
    obs, actions, rewards, next_obs, terminal = replay.sample(2)
    assert set(actions.tolist()) == {1, 2}
    torch.testing.assert_close(next_obs, obs + 1)
    assert replay.size == 2
    assert terminal.sum() == 1


def test_evaluation_does_not_change_training_state():
    torch.set_num_threads(1)
    agent = DQNAgent(388, 5, seed=42)
    weights = copy.deepcopy(agent.online.state_dict())
    exploration = copy.deepcopy(agent.exploration_rng.bit_generator.state)
    replay = copy.deepcopy(agent.replay.rng.bit_generator.state)
    result = evaluate(agent, GridWorldConfig(condition="D", max_steps=10), episodes=2)
    assert result["episodes"] == 2
    assert agent.online.training
    assert exploration == agent.exploration_rng.bit_generator.state
    assert replay == agent.replay.rng.bit_generator.state
    for name, value in agent.online.state_dict().items():
        torch.testing.assert_close(value, weights[name])


def test_learning_updates_online_but_target_is_frozen_between_syncs():
    torch.set_num_threads(1)
    agent = DQNAgent(2, 2, DQNConfig(batch_size=2, learning_starts=0,
                                   train_frequency=1, target_update_interval=3), seed=1)
    before = copy.deepcopy(agent.online.state_dict())
    for i in range(2):
        agent.replay.add(np.array([1., 0.], dtype=np.float32), i, 1,
                         np.array([0., 1.], dtype=np.float32), True)
    assert np.isfinite(agent.update(1))
    assert any(not torch.equal(value, before[name]) for name, value in agent.online.state_dict().items())
    for name, value in agent.target.state_dict().items():
        torch.testing.assert_close(value, before[name])
    assert all(not parameter.requires_grad for parameter in agent.target.parameters())
    agent.update(3)
    for name, value in agent.target.state_dict().items():
        torch.testing.assert_close(value, agent.online.state_dict()[name])


@pytest.mark.parametrize("condition", ["A", "D"])
def test_training_reproducibility_and_checkpoint_roundtrip(tmp_path, condition):
    config = TrainingConfig(total_steps=32, evaluation_interval=16,
        evaluation_episodes=1, final_evaluation_episodes=2,
        environment=GridWorldConfig(condition=condition, max_steps=8),
        agent=DQNConfig(batch_size=4, learning_starts=4, train_frequency=1))
    left = train(config, tmp_path / "left")
    right = train(config, tmp_path / "right")
    agent, env_config = load_policy(tmp_path / "left" / "policy.pt")
    right_agent, _ = load_policy(tmp_path / "right" / "policy.pt")
    for name, value in agent.online.state_dict().items():
        torch.testing.assert_close(value, right_agent.online.state_dict()[name], rtol=0, atol=0)
    evaluation_seed = json.loads((tmp_path / "left" / "config.json").read_text())["seeds"]["evaluation"]
    result = evaluate(agent, env_config, episodes=2, seed=evaluation_seed)
    for name, value in result.items():
        assert value == left["final_evaluation"][name]
        assert value == right["final_evaluation"][name]
    assert left["evaluation_steps"] == 32
    assert (tmp_path / "left" / "episodes.csv").read_text() == (tmp_path / "right" / "episodes.csv").read_text()
    with (tmp_path / "left" / "evaluations.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["step"]) for row in rows] == [0, 16, 32]
    with pytest.raises(FileExistsError):
        train(config, tmp_path / "left")
