import copy
import csv
import json

import numpy as np
import pytest
import torch

from rltv.dqn import DQNAgent, DQNConfig
from rltv.env import GridWorldConfig
from rltv.evaluate import evaluate, load_policy
from rltv.rnd import RND, RNDConfig, RNDDQNAgent
from rltv.train import TrainingConfig, train


def test_target_is_frozen_and_optimizer_only_contains_predictor():
    torch.set_num_threads(1)
    model = RND(3, RNDConfig(hidden_size=16, feature_size=4), seed=12)
    target_before = copy.deepcopy(model.target.state_dict())
    predictor_before = copy.deepcopy(model.predictor.state_dict())
    parameters = {id(p) for group in model.optimizer.param_groups for p in group["params"]}
    assert parameters == {id(p) for p in model.predictor.parameters()}
    assert all(not p.requires_grad for p in model.target.parameters())
    model.train()
    assert not model.target.training
    for _ in range(20):
        metrics = model.update(torch.tensor([[1., 0., 0.], [0., 1., 0.]]))
    assert all(np.isfinite(value) for value in metrics.values())
    assert all(p.grad is None for p in model.target.parameters())
    for name, value in model.target.state_dict().items():
        torch.testing.assert_close(value, target_before[name], rtol=0, atol=0)
    assert any(not torch.equal(p, predictor_before[name]) for name, p in model.predictor.state_dict().items())


def test_bonus_formula_and_familiar_observation_learning():
    model = RND(3, RNDConfig(hidden_size=16, feature_size=4), seed=9)
    observation = np.array([1., 0., 0.], dtype=np.float32)
    tensor = torch.from_numpy(observation)[None]
    with torch.no_grad():
        expected = float((model.predictor(tensor) - model.target(tensor)).square().mean())
    initial = model.bonus(observation)
    assert initial == pytest.approx(expected)
    target = model.target(tensor).detach().clone()
    for _ in range(300):
        model.update(tensor)
    assert model.bonus(observation) < initial * 0.01
    torch.testing.assert_close(model.target(tensor), target, rtol=0, atol=0)


def test_same_next_observation_has_same_raw_bonus_for_different_actions():
    agent = RNDDQNAgent(3, 2, seed=2)
    obs = np.array([1., 0., 0.], dtype=np.float32)
    nxt = np.array([0., 1., 0.], dtype=np.float32)
    first = agent.collection_bonus(obs, 0, nxt)
    second = agent.collection_bonus(nxt, 1, nxt)
    assert first["raw"] == second["raw"]


def test_distillation_objective_is_invariant_to_ordering_same_observations():
    model = RND(3, seed=10)
    observations = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    ordered, targets, _ = model.quantities(observations)
    shuffled, shuffled_targets, _ = model.quantities(observations.flip(0))
    torch.testing.assert_close(ordered, shuffled.flip(0))
    torch.testing.assert_close(targets, shuffled_targets.flip(0))
    torch.testing.assert_close(ordered.mean(), shuffled.mean())


def test_evaluation_freezes_rnd_and_normalization():
    agent = RNDDQNAgent(388, 5, seed=4)
    weights = copy.deepcopy(agent.rnd.state_dict())
    stats = copy.deepcopy(vars(agent.reward_scale))
    replay_rng = copy.deepcopy(agent.replay.rng.bit_generator.state)
    explore_rng = copy.deepcopy(agent.exploration_rng.bit_generator.state)
    evaluate(agent, GridWorldConfig(condition="D", max_steps=8), episodes=2)
    assert vars(agent.reward_scale) == stats
    assert replay_rng == agent.replay.rng.bit_generator.state
    assert explore_rng == agent.exploration_rng.bit_generator.state
    for name, value in agent.rnd.state_dict().items():
        torch.testing.assert_close(value, weights[name], rtol=0, atol=0)


def test_zero_beta_preserves_baseline_initialization_and_learning():
    config = DQNConfig(hidden_size=16, batch_size=4, learning_starts=4, train_frequency=1)
    baseline = DQNAgent(3, 2, config, seed=18)
    curiosity = RNDDQNAgent(3, 2, config, seed=18, rnd_config=RNDConfig(beta=0))
    rng = np.random.default_rng(42)
    for step in range(1, 41):
        obs, nxt = rng.random((2, 3), dtype=np.float32)
        action = baseline.act(obs, step=step)
        assert action == curiosity.act(obs, step=step)
        assert curiosity.collection_bonus(obs, action, nxt)["weighted"] == 0
        for agent in (baseline, curiosity):
            agent.replay.add(obs, action, float(step % 5 == 0), nxt, step % 5 == 0)
            agent.update(step)
    for name, value in baseline.online.state_dict().items():
        torch.testing.assert_close(value, curiosity.online.state_dict()[name], rtol=0, atol=0)


def test_reproducibility_reward_logging_and_checkpoint_roundtrip(tmp_path):
    config = TrainingConfig(method="rnd", rnd=RNDConfig(), total_steps=32,
        evaluation_interval=16, evaluation_episodes=1, final_evaluation_episodes=2,
        environment=GridWorldConfig(condition="D", max_steps=8),
        agent=DQNConfig(batch_size=4, learning_starts=4, train_frequency=1))
    summary = train(config, tmp_path / "left")
    train(config, tmp_path / "right")
    for filename in ("intrinsic.csv", "auxiliary.csv"):
        assert (tmp_path / "left" / filename).read_text() == (tmp_path / "right" / filename).read_text()
    with (tmp_path / "left" / "intrinsic.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 32
    for row in rows:
        assert float(row["weighted"]) == pytest.approx(0.01 * float(row["scaled"]))
        assert float(row["training_reward"]) == pytest.approx(float(row["extrinsic"]) + float(row["weighted"]))
    agent, env_config = load_policy(tmp_path / "left" / "policy.pt")
    right, _ = load_policy(tmp_path / "right" / "policy.pt")
    assert agent.reward_scale.count == 32
    for name, value in agent.rnd.state_dict().items():
        torch.testing.assert_close(value, right.rnd.state_dict()[name], rtol=0, atol=0)
    metadata = json.loads((tmp_path / "left" / "config.json").read_text())
    assert metadata["seeds"]["rnd"] == agent.rnd_seed
    result = evaluate(agent, env_config, episodes=2, seed=metadata["seeds"]["evaluation"])
    assert result["success_rate"] == summary["final_evaluation"]["success_rate"]


def test_configuration_rejects_mixed_curiosity_modules():
    from rltv.icm import ICMConfig
    with pytest.raises(ValueError):
        TrainingConfig(method="rnd", rnd=RNDConfig(), icm=ICMConfig())
    with pytest.raises(ValueError):
        TrainingConfig(method="rnd")
