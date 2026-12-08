import copy
import csv
import json

import numpy as np
import pytest
import torch

from rltv.dqn import DQNAgent, DQNConfig
from rltv.env import Action, GridWorld, GridWorldConfig
from rltv.evaluate import evaluate, load_policy
from rltv.icm import ICM, ICMConfig, ICMDQNAgent, RewardScale
from rltv.train import TrainingConfig, train


def tensors():
    obs = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
    return obs, torch.tensor([0, 1]), obs.flip(0)


def test_bonus_formula_and_forward_gradients():
    torch.set_num_threads(1)
    model = ICM(3, 2, ICMConfig(feature_size=4, hidden_size=8), seed=12)
    obs, actions, nxt = tensors()
    errors, logits, features, next_features = model.quantities(obs, actions, nxt)
    inputs = torch.cat((features.detach(), torch.nn.functional.one_hot(actions, 2)), dim=-1)
    expected = 0.5 * (model.forward_model(inputs) - next_features.detach()).square().mean(dim=-1)
    torch.testing.assert_close(errors, expected)
    assert model.bonus(obs[0].numpy(), 0, nxt[0].numpy()) == pytest.approx(float(errors[0].detach()))
    errors.mean().backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(p.grad is None for p in model.inverse.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.forward_model.parameters())


def test_inverse_features_and_forward_model_learn_controlled_transitions():
    torch.set_num_threads(1)
    model = ICM(3, 2, ICMConfig(feature_size=4, hidden_size=16, learning_rate=0.003), seed=8)
    before = copy.deepcopy(model.encoder.state_dict())
    for _ in range(300):
        metrics = model.update(*tensors())
    assert metrics["icm_inverse_accuracy"] == 1
    assert metrics["icm_inverse_loss"] < 0.02
    assert metrics["icm_forward_loss"] < 0.01
    assert all(np.isfinite(value) for value in metrics.values())
    assert any(not torch.equal(p, before[name]) for name, p in model.encoder.state_dict().items())


def test_scaling_is_uncentered_bounded_and_finite():
    scale = RewardScale(floor=0.001, clip=2)
    assert scale.transform(0) == (0, 0.001, False)
    value, rms, clipped = scale.transform(2)
    assert rms == pytest.approx(np.sqrt(2))
    assert value == pytest.approx(np.sqrt(2)) and not clipped
    for _ in range(100):
        scale.transform(0)
    value, rms, clipped = scale.transform(20)
    assert value == 2 and clipped
    with pytest.raises(FloatingPointError):
        scale.transform(float("nan"))


def test_icm_has_separate_weights_and_does_not_change_dqn_initialization():
    baseline = DQNAgent(3, 2, seed=10)
    agent = ICMDQNAgent(3, 2, seed=10)
    for name, p in agent.online.state_dict().items():
        torch.testing.assert_close(p, baseline.online.state_dict()[name], rtol=0, atol=0)
    assert agent.exploration_rng.bit_generator.state == baseline.exploration_rng.bit_generator.state
    q_before = copy.deepcopy(agent.online.state_dict())
    agent.icm.update(*tensors())
    for name, p in agent.online.state_dict().items():
        torch.testing.assert_close(p, q_before[name], rtol=0, atol=0)


def test_evaluation_freezes_icm_and_scaling():
    agent = ICMDQNAgent(388, 5, seed=4)
    env = GridWorld(GridWorldConfig(condition="D"))
    obs, _ = env.reset(seed=9)
    nxt, _, _, _, _ = env.step(Action.RIGHT)
    agent.collection_bonus(obs, Action.RIGHT, nxt)
    weights = copy.deepcopy(agent.icm.state_dict())
    scale = copy.deepcopy(vars(agent.reward_scale))
    evaluate(agent, GridWorldConfig(condition="D", max_steps=8), episodes=2)
    assert vars(agent.reward_scale) == scale
    for name, p in agent.icm.state_dict().items():
        torch.testing.assert_close(p, weights[name], rtol=0, atol=0)


def test_icm_training_rewards_reproducibility_and_checkpoint(tmp_path):
    config = TrainingConfig(method="icm", icm=ICMConfig(), total_steps=32,
        evaluation_interval=16, evaluation_episodes=1, final_evaluation_episodes=2,
        environment=GridWorldConfig(condition="D", max_steps=8),
        agent=DQNConfig(batch_size=4, learning_starts=4, train_frequency=1))
    left = train(config, tmp_path / "left")
    train(config, tmp_path / "right")
    for filename in ("intrinsic.csv", "auxiliary.csv"):
        assert (tmp_path / "left" / filename).read_text() == (tmp_path / "right" / filename).read_text()
    with (tmp_path / "left" / "intrinsic.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 32
    for row in rows:
        assert float(row["weighted"]) == pytest.approx(config.icm.beta * float(row["scaled"]))
        assert float(row["training_reward"]) == pytest.approx(float(row["extrinsic"]) + float(row["weighted"]))
    a, env_config = load_policy(tmp_path / "left" / "policy.pt")
    b, _ = load_policy(tmp_path / "right" / "policy.pt")
    for name, p in a.icm.state_dict().items():
        torch.testing.assert_close(p, b.icm.state_dict()[name], rtol=0, atol=0)
    assert a.reward_scale.count == 32
    seed = json.loads((tmp_path / "left" / "config.json").read_text())["seeds"]["evaluation"]
    assert evaluate(a, env_config, episodes=2, seed=seed)["success_rate"] == left["final_evaluation"]["success_rate"]


def test_replay_preserves_collection_time_rewards():
    agent = ICMDQNAgent(3, 2, seed=0)
    obs, actions, nxt = tensors()
    bonus = agent.collection_bonus(obs[0].numpy(), 0, nxt[0].numpy())
    agent.replay.add(obs[0], 0, 1 + bonus["weighted"], nxt[0], False,
        extrinsic_reward=1, raw_intrinsic_reward=bonus["raw"], scaled_intrinsic_reward=bonus["scaled"])
    reward_before = agent.replay.rewards[0].copy()
    agent.icm.update(obs, actions, nxt)
    assert agent.replay.rewards[0] == reward_before
    assert agent.replay.extrinsic_rewards[0] == 1
    assert agent.replay.raw_intrinsic_rewards[0] == pytest.approx(bonus["raw"])


def test_zero_beta_preserves_baseline_learning_exactly():
    torch.set_num_threads(1)
    config = DQNConfig(hidden_size=16, batch_size=4, learning_starts=4, train_frequency=1)
    baseline = DQNAgent(3, 2, config, seed=18)
    curiosity = ICMDQNAgent(3, 2, config, seed=18, icm_config=ICMConfig(beta=0))
    rng = np.random.default_rng(42)
    for step in range(1, 41):
        obs, nxt = rng.random((2, 3), dtype=np.float32)
        a = baseline.act(obs, step=step)
        assert a == curiosity.act(obs, step=step)
        bonus = curiosity.collection_bonus(obs, a, nxt)
        assert bonus["weighted"] == 0
        for agent in (baseline, curiosity):
            agent.replay.add(obs, a, float(step % 5 == 0), nxt, step % 5 == 0)
            agent.update(step)
    for name, value in baseline.online.state_dict().items():
        torch.testing.assert_close(value, curiosity.online.state_dict()[name], rtol=0, atol=0)


def test_probe_matches_current_inputs_but_changes_transition_predictability():
    from rltv.probe_icm import dataset
    batches = [dataset(condition, 1024, 301) for condition in "CDE"]
    for observations, actions, _ in batches:
        torch.testing.assert_close(observations, batches[0][0], rtol=0, atol=0)
        assert torch.all(actions == Action.INTERACT)
    residuals = []
    for _, _, nxt in batches:
        pixels = nxt[:, -64:].reshape(128, 8, 64)
        residuals.append(float(pixels.var(dim=0, unbiased=False).mean()))
    assert residuals[0] == 0
    assert residuals[1] > 0.2
    assert residuals[2] > 0.15
