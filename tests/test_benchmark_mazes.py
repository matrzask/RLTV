from rltv.benchmark_mazes import learning_steps, random_walk_probe
from rltv.env import GridWorldConfig


def test_learning_threshold_distinguishes_transient_success():
    curve = [{"step": str(i * 5000), "success_rate": str(value)}
             for i, value in enumerate([0, 1, 0, 1, 1])]
    assert learning_steps(curve) == (5000, 15000)
    assert learning_steps(curve[:3]) == (5000, None)
    assert learning_steps(curve[:1]) == (None, None)


def test_random_policy_reference_is_reproducible():
    environment = GridWorldConfig(max_steps=10)
    left = random_walk_probe(environment, episodes=3, seed=8)
    right = random_walk_probe(environment, episodes=3, seed=8)
    assert left == right
    assert left["random_success"] == 0  # Shortest path needs twelve moves.
    assert left["random_mean_unique_cells"] >= 1
