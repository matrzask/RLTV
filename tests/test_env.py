import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rltv.env import Action, GridWorld, GridWorldConfig


@pytest.mark.parametrize("condition", list("ABCDE"))
def test_gym_api_and_shortest_path(condition):
    env = GridWorld(GridWorldConfig(condition=condition))
    check_env(env, skip_render_check=True)
    observation, _ = env.reset(seed=12)
    assert env.observation_space.contains(observation)
    path = env.shortest_path()
    assert len(path) == 12
    assert env.distractor not in [env.start, env.goal]
    for action in path:
        _, reward, terminated, truncated, info = env.step(action)
        if not terminated:
            assert reward == 0
    assert terminated and not truncated and reward == 1
    assert info["success"] and info["triggers"] == 0
    with pytest.raises(RuntimeError):
        env.step(Action.INTERACT)


def at_distractor(condition, seed=7):
    env = GridWorld(GridWorldConfig(condition=condition))
    env.reset(seed=seed)
    for action in env.shortest_path(target=env.distractor):
        env.step(action)
    return env


def test_cycle_is_observable_and_repeats():
    env = at_distractor("C")
    original = env.patch.copy()
    original_phase = env.phase
    for i in range(8):
        _, reward, terminated, truncated, info = env.step(Action.INTERACT)
        assert env.phase == (original_phase + i + 1) % 8
        np.testing.assert_array_equal(env.patch, env.patterns[env.phase])
        assert reward == 0 and not terminated and not truncated
        assert info["valid_trigger"]
    np.testing.assert_array_equal(original, env.patch)


@pytest.mark.parametrize("condition", list("ACDE"))
def test_no_patch_update_without_valid_interaction(condition):
    env = GridWorld(GridWorldConfig(condition=condition))
    env.reset(seed=4)
    patch = env.patch.copy()
    _, reward, _, _, info = env.step(Action.INTERACT)
    assert not info["valid_trigger"] and reward == 0
    env.step(Action.RIGHT)
    np.testing.assert_array_equal(env.patch, patch)
    env = at_distractor(condition)
    patch = env.patch.copy()
    env.step(Action.LEFT)  # Wall collision is not a trigger.
    np.testing.assert_array_equal(env.patch, patch)


@pytest.mark.parametrize("condition", list("BCDE"))
def test_balanced_reproducible_sampling(condition):
    left, right = at_distractor(condition), at_distractor(condition)
    samples = []
    for _ in range(100):
        a = left.step(Action.INTERACT)
        b = right.step(Action.INTERACT)
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:] == b[1:]
        assert left.patch.sum() == 32
        samples.append(left.patch.tobytes())
        if condition in "CE":
            assert any(np.array_equal(left.patch, pattern) for pattern in left.patterns)
    assert len(set(samples)) >= (90 if condition in "BD" else 7)


def test_persistent_noise_updates_without_trigger():
    env = GridWorld(GridWorldConfig(condition="B"))
    env.reset(seed=42)
    patterns = [env.patch.tobytes()]
    for _ in range(10):
        _, _, _, _, info = env.step(Action.INTERACT)
        assert not info["valid_trigger"]
        patterns.append(env.patch.tobytes())
    assert len(set(patterns)) > 1


def test_conditions_have_identical_physical_dynamics_and_reset_library():
    envs = [GridWorld(GridWorldConfig(condition=c)) for c in "ABCDE"]
    observations = [env.reset(seed=91)[0] for env in envs]
    for observation in observations:
        np.testing.assert_array_equal(observation[:324], observations[0][:324])
    for observation in observations[3:]:
        np.testing.assert_array_equal(observation[324:], observations[2][324:])
    actions = [Action.DOWN, Action.DOWN, Action.INTERACT, Action.LEFT, Action.UP, Action.UP]
    for action in actions:
        transitions = [env.step(action) for env in envs]
        for transition in transitions[1:]:
            np.testing.assert_array_equal(transition[0][:324], transitions[0][0][:324])
            assert transition[1:] == transitions[0][1:]


def test_time_limit_and_goal_termination_are_distinct():
    env = GridWorld(GridWorldConfig(max_steps=1))
    env.reset(seed=0)
    _, reward, terminated, truncated, _ = env.step(Action.UP)
    assert truncated and not terminated and reward == 0
    env = GridWorld(GridWorldConfig(max_steps=12))
    env.reset(seed=0)
    for action in env.shortest_path():
        _, reward, terminated, truncated, _ = env.step(action)
    assert terminated and not truncated and reward == 1


def test_renderers_and_invalid_actions():
    ansi = GridWorld(render_mode="ansi")
    ansi.reset(seed=0)
    assert "@" in ansi.render()
    rgb = GridWorld(render_mode="rgb_array")
    rgb.reset(seed=0)
    assert rgb.render().shape == (216, 432, 3)
    assert rgb.render().dtype == np.uint8
    with pytest.raises(ValueError):
        ansi.step(5)
    with pytest.raises(ValueError):
        GridWorldConfig(condition="invalid")
