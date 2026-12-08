import json

import pytest

from rltv.compare_methods import intrinsic_summary, compare_batches


@pytest.mark.parametrize("method", ["icm", "rnd"])
def test_intrinsic_windows_count_no_trigger_as_missing(tmp_path, method):
    for condition in "ABCDE":
        run = tmp_path / f"{method}_{condition}_seed101"
        run.mkdir()
        (run / "intrinsic.csv").write_text(
            "step,valid_trigger,raw,scaled,weighted,scale,clipped\n"
            "1,1,2,1,0.01,2,0\n20,0,1,0.5,0.005,2,0\n90,0,0.1,0.05,0.0005,2,0\n")
    rows = intrinsic_summary(tmp_path, [101], 100, method)
    assert len(rows) == 20
    early = next(row for row in rows if row["condition"] == "C" and row["window"] == "early" and row["valid_trigger"] == 1)
    late = next(row for row in rows if row["condition"] == "C" and row["window"] == "late" and row["valid_trigger"] == 1)
    assert early["count"] == 1 and early["raw"] == 2
    assert late["count"] == 0 and late["raw"] is None


def test_method_comparison_rejects_different_dqn_backbones(tmp_path):
    from dataclasses import asdict
    from rltv.train import TrainingConfig
    from rltv.icm import ICMConfig
    configs = [asdict(TrainingConfig()), asdict(TrainingConfig(method="icm", icm=ICMConfig()))]
    configs[1]["agent"]["gamma"] = 0.99
    for name, config in zip(("dqn", "icm"), configs):
        root = tmp_path / name
        root.mkdir()
        (root / "manifest.json").write_text(json.dumps({"config": config, "seeds": [101, 102]}))
    with pytest.raises(ValueError, match="Shared training"):
        compare_batches(tmp_path / "dqn", tmp_path / "icm", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_three_method_comparison_checks_rnd_backbone(tmp_path):
    from dataclasses import asdict
    from rltv.train import TrainingConfig
    from rltv.icm import ICMConfig
    from rltv.rnd import RNDConfig
    configs = {"dqn": asdict(TrainingConfig()),
               "icm": asdict(TrainingConfig(method="icm", icm=ICMConfig())),
               "rnd": asdict(TrainingConfig(method="rnd", rnd=RNDConfig()))}
    configs["rnd"]["agent"]["gamma"] = 0.99
    for name, config in configs.items():
        root = tmp_path / name
        root.mkdir()
        (root / "manifest.json").write_text(json.dumps({"config": config, "seeds": [101, 102]}))
    with pytest.raises(ValueError, match="Shared training"):
        compare_batches(tmp_path / "dqn", tmp_path / "icm", tmp_path / "out", tmp_path / "rnd")
    assert not (tmp_path / "out").exists()


def test_saved_rnd_target_audit_detects_changed_target(tmp_path):
    import numpy as np
    import torch
    from dataclasses import asdict
    from rltv.rnd import RND, RNDConfig
    from rltv.compare_methods import audit_rnd_targets
    agent_seed = 10
    rnd_seed = int(np.random.SeedSequence(agent_seed).spawn(4)[3].generate_state(1)[0])
    config = RNDConfig(hidden_size=8, feature_size=4)
    model = RND(3, config, rnd_seed)
    for condition in "ABCDE":
        root = tmp_path / f"rnd_{condition}_seed101"
        root.mkdir()
        torch.save({"seed": agent_seed, "observation_size": 3, "rnd_config": asdict(config),
                    "rnd": model.state_dict()}, root / "policy.pt")
    assert len(audit_rnd_targets(tmp_path, [101])) == 5
    with torch.no_grad():
        next(model.target.parameters()).add_(1)
    torch.save({"seed": agent_seed, "observation_size": 3, "rnd_config": asdict(config),
                "rnd": model.state_dict()}, tmp_path / "rnd_A_seed101" / "policy.pt")
    with pytest.raises(AssertionError):
        audit_rnd_targets(tmp_path, [101])
