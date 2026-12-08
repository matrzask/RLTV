import json
from dataclasses import asdict

import pytest

from rltv.compare import analyze, read_csv
from rltv.train import TrainingConfig


def make_batch(path):
    config = asdict(TrainingConfig())
    (path / "manifest.json").write_text(json.dumps({"config": config, "seeds": [101, 102]}))
    for condition in "ABCDE":
        for seed in [101, 102]:
            run = path / f"dqn_{condition}_seed{seed}"
            run.mkdir()
            actual = {**config, "seed": seed,
                      "environment": {**config["environment"], "condition": condition}}
            (run / "config.json").write_text(json.dumps({"config": actual}))
            success = {("C", 101): 1.0, ("D", 102): 0.4}.get((condition, seed), 0.0)
            (run / "summary.json").write_text(json.dumps({
                "status": "complete", "training_steps": 25000,
                "normalized_success_auc": success / 2, "wall_seconds": 1,
                "final_evaluation": {"success_rate": success, "steps_to_goal": 12 if success else None,
                    "triggers_per_100_steps": 0, "near_distractor_fraction": 0,
                    "training_successes": 1}}))
            (run / "episodes.csv").write_text(
                "step,steps,triggers,near_distractor_fraction\n100,100,10,0.5\n25000,100,2,0.2\n")
            (run / "evaluations.csv").write_text(f"step,success_rate\n0,0\n25000,{success}\n")


def test_comparison_preserves_seed_contrasts_and_late_window(tmp_path, monkeypatch):
    make_batch(tmp_path)
    monkeypatch.setattr("rltv.compare.plot_comparison", lambda *args: None)
    analyze(tmp_path)
    contrasts = read_csv(tmp_path / "primary_contrast.csv")
    assert [float(row["C_minus_D_final_success"]) for row in contrasts] == [1, -0.4]
    groups = {row["condition"]: row for row in read_csv(tmp_path / "by_condition.csv")}
    assert float(groups["C"]["final_success_mean"]) == 0.5
    assert float(groups["D"]["final_success_mean"]) == 0.2
    rows = read_csv(tmp_path / "per_seed.csv")
    assert len(rows) == 10
    assert all(float(row["late_training_triggers_per_100_steps"]) == 2 for row in rows)
    assert all(int(row["training_triggers"]) == 12 for row in rows)


def test_comparison_rejects_mismatched_training_settings(tmp_path):
    make_batch(tmp_path)
    path = tmp_path / "dqn_A_seed101" / "config.json"
    metadata = json.loads(path.read_text())
    metadata["config"]["agent"]["gamma"] = 0.99
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="mismatched"):
        analyze(tmp_path)


def test_comparison_does_not_silently_drop_missing_runs(tmp_path):
    make_batch(tmp_path)
    (tmp_path / "dqn_A_seed101" / "summary.json").unlink()
    with pytest.raises(FileNotFoundError):
        analyze(tmp_path)
