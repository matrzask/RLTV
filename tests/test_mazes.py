from dataclasses import asdict
import json

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rltv.env import Action, GridWorld, GridWorldConfig
from rltv.dqn import DQNConfig
from rltv.evaluate import evaluate, load_policy
from rltv.icm import ICMConfig
from rltv.rnd import RNDConfig
from rltv.train import TrainingConfig, config_from_dict, train


@pytest.mark.parametrize("height,width", [(9, 9), (11, 11), (15, 15), (19, 19), (9, 15)])
def test_generated_mazes_are_reproducible_connected_and_observable(height, width):
    config = GridWorldConfig(maze="branching", height=height, width=width)
    env, repeated = GridWorld(config), GridWorld(config)
    assert env.layout == repeated.layout
    assert env.observation_space.shape == (4 * height * width + 64,)
    assert len(env.shortest_path()) == 2 * (max(height, width) - 1)
    assert len(env.shortest_path(target=env.distractor)) == 2
    check_env(env, skip_render_check=True)
    env.reset(seed=12)
    visited = {env.start}
    for action in env.shortest_path():
        observation, reward, terminated, truncated, info = env.step(action)
        visited.add(env.position)
        assert env.observation_space.contains(observation)
    assert terminated and not truncated and reward == 1
    assert env.distractor not in visited
    assert config_from_dict({"environment": asdict(config)}).environment == config


def test_explicit_distance_and_independent_geometry_seed():
    a = GridWorld(GridWorldConfig(maze="branching", height=15, width=15, goal_distance=30))
    b = GridWorld(GridWorldConfig(maze="branching", height=15, width=15, maze_seed=18, goal_distance=30))
    assert len(a.shortest_path()) == len(b.shortest_path()) == 30
    assert a.layout != b.layout
    original = a.layout
    a.reset(seed=100)
    a.reset(seed=200)
    assert a.layout == original
    with pytest.raises(ValueError, match="unavailable"):
        GridWorld(GridWorldConfig(maze="branching", goal_distance=1000))


def test_rectangular_custom_layout_and_rendering():
    layout = ["########", "#S....G#", "#T######", "########"]
    config = GridWorldConfig(maze="custom", layout=layout)
    assert config.height == 4 and config.width == 8
    assert config.layout == tuple(layout)
    env = GridWorld(config, render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (192,)
    assert env.render().shape == (192, 408, 3)
    ansi = GridWorld(config, render_mode="ansi")
    ansi.reset(seed=0)
    assert len(ansi.render().splitlines()) == 8  # Show the entire taller TV patch.
    assert len(env.shortest_path()) == 5
    for action in env.shortest_path():
        _, _, terminated, _, _ = env.step(action)
    assert terminated


@pytest.mark.parametrize("layout", [[], ["###", "#S#", "###"],
    ["#####", "#STG#", "####"], ["#####", "#S?G#", "#T..#", "#####"],
    ["S####", "#..G#", "#T..#", "#####"],
    ["#######", "#S#..G#", "#T#####", "#######"]])
def test_invalid_layouts_fail_early(layout):
    with pytest.raises(ValueError):
        GridWorldConfig(maze="custom", layout=layout)


@pytest.mark.parametrize("kwargs", [{"maze": "classic", "height": 11},
    {"maze": "branching", "height": 10}, {"maze": "branching", "width": 5},
    {"maze": "unknown"}, {"maze": "custom"}, {"maze_seed": -1}])
def test_invalid_generation_settings(kwargs):
    with pytest.raises(ValueError):
        GridWorldConfig(**kwargs)


@pytest.mark.parametrize("method", ["dqn", "icm", "rnd"])
@pytest.mark.parametrize("environment", [
    GridWorldConfig(maze="branching", height=11, width=11, condition="D", max_steps=8),
    GridWorldConfig(maze="custom", layout=("########", "#S....G#", "#T######", "########"), condition="D", max_steps=8)])
def test_all_agents_train_and_reload_nondefault_observation_size(tmp_path, method, environment):
    config = TrainingConfig(method=method, total_steps=16, evaluation_interval=8,
        evaluation_episodes=1, final_evaluation_episodes=1,
        agent=DQNConfig(hidden_size=16, learning_starts=4, batch_size=4, train_frequency=1),
        environment=environment,
        icm=ICMConfig() if method == "icm" else None,
        rnd=RNDConfig() if method == "rnd" else None)
    summary = train(config, tmp_path / method)
    agent, environment = load_policy(tmp_path / method / "policy.pt")
    assert environment == config.environment
    assert agent.online[0].in_features == 4 * environment.height * environment.width + 64
    assert summary["training_seconds"] > 0 and summary["evaluation_seconds"] > 0
    metadata = json.loads((tmp_path / method / "config.json").read_text())
    result = evaluate(agent, environment, episodes=1, seed=metadata["seeds"]["evaluation"])
    for metric, value in result.items():
        assert value == summary["final_evaluation"][metric]


@pytest.mark.parametrize("condition", list("ABCDE"))
def test_noise_and_physics_on_larger_layouts(condition):
    env = GridWorld(GridWorldConfig(maze="branching", height=15, width=15, condition=condition))
    env.reset(seed=2)
    for action in env.shortest_path(target=env.distractor):
        env.step(action)
    position = env.position
    before = env.patch.copy()
    _, reward, terminated, truncated, info = env.step(Action.INTERACT)
    assert env.position == position and info["valid_trigger"]
    assert reward == 0 and not terminated and not truncated
    if condition == "A":
        np.testing.assert_array_equal(env.patch, before)
    else:
        assert env.patch.sum() == 32
