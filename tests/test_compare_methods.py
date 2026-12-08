import json

import pytest

from rltv.compare_methods import intrinsic_summary, compare_batches


def test_intrinsic_windows_count_no_trigger_as_missing(tmp_path):
    for condition in "ABCDE":
        run = tmp_path / f"icm_{condition}_seed101"
        run.mkdir()
        (run / "intrinsic.csv").write_text(
            "step,valid_trigger,raw,scaled,weighted,scale,clipped\n"
            "1,1,2,1,0.01,2,0\n20,0,1,0.5,0.005,2,0\n90,0,0.1,0.05,0.0005,2,0\n")
    rows = intrinsic_summary(tmp_path, [101], 100)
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
