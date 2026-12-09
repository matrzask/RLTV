import json

import pytest

from rltv.overnight import (Scheduler, completed, latest_attempt, make_manifest,
                            readiness, save, validate_run)
from rltv.overnight_analysis import analyze, windows
from rltv.train import config_from_dict, train


def test_default_matrix_is_balanced_and_separates_pilots():
    manifest = make_manifest()
    jobs = manifest["jobs"]
    assert len(jobs) == 88
    assert manifest["training_steps"] == 8600000
    assert sum(j["phase"] == "pilot" for j in jobs) == 20
    assert sum(j["phase"] == "primary" for j in jobs) == 54
    assert sum(j["phase"] == "controls" for j in jobs) == 12
    for size in (11, 15):
        agents = [j["config"]["agent"] for j in jobs if j.get("size") == size]
        assert all(agent == agents[0] for agent in agents)
        assert agents[0]["epsilon_decay_steps"] == 60000
    assert {j["seed"] for j in jobs if j["phase"] == "pilot"} == {401, 402}
    assert {j["seed"] for j in jobs if j["phase"] == "primary"} == {501, 502, 503}


@pytest.mark.parametrize("kwargs", [{"seeds": (401,)}, {"seeds": (501, 501)},
    {"sizes": (11, 11)}, {"steps": 0}, {"epsilon_decay": 0}, {"sizes": (10,)}])
def test_invalid_specs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        make_manifest(**kwargs)


@pytest.fixture
def tiny_run(tmp_path):
    manifest = make_manifest(sizes=(11,), seeds=(501,), smoke=True)
    job = next(j for j in manifest["jobs"] if j["phase"] == "pilot" and j["method"] == "icm" and j["condition"] == "A")
    jobroot = tmp_path / "runs" / job["name"]
    jobroot.mkdir(parents=True)
    path = jobroot / "attempt_0001"
    train(config_from_dict(job["config"]), path)
    save(jobroot / "attempt_0001.json", {"number": 1, "path": str(path.relative_to(tmp_path)), "status": "complete"})
    return tmp_path, manifest, job, path


def test_completed_runs_are_validated_and_skipped(tiny_run, monkeypatch):
    output, manifest, job, path = tiny_run
    assert completed(output, job, manifest)
    monkeypatch.setattr("rltv.overnight.subprocess.Popen", lambda *a, **k: pytest.fail("must skip completed run"))
    assert Scheduler(output, manifest, 1).execute(job)[1] == "complete (reused)"
    metadata = json.loads((path / "config.json").read_text())
    metadata["config"]["agent"]["gamma"] = 0.9
    save(path / "config.json", metadata)
    assert not completed(output, job, manifest)
    assert "retry-failed" in Scheduler(output, manifest, 1).execute(job)[1]


def test_retry_preserves_previous_attempt(tiny_run, monkeypatch):
    output, manifest, job, path = tiny_run
    (path / "summary.json").unlink()
    (output / "configs").mkdir()
    save(output / "configs" / f"{job['name']}.json", job["config"])
    monkeypatch.setattr("rltv.train._git_metadata", lambda: {})

    class Child:
        def __init__(self, command, **kwargs):
            train(config_from_dict(job["config"]), command[command.index("--output") + 1])
        def wait(self):
            return 0

    monkeypatch.setattr("rltv.overnight.subprocess.Popen", Child)
    assert Scheduler(output, manifest, 1, retry=True).execute(job)[1] == "complete"
    assert path.is_dir() and not (path / "summary.json").exists()
    assert latest_attempt(output, job)["number"] == 2
    assert completed(output, job, manifest)


def test_truncated_curiosity_log_invalidates_completion(tiny_run):
    output, manifest, job, path = tiny_run
    lines = (path / "intrinsic.csv").read_text().splitlines()
    (path / "intrinsic.csv").write_text("\n".join(lines[:-1]) + "\n")
    assert not completed(output, job, manifest)


def test_nonfinite_curiosity_log_invalidates_completion(tiny_run):
    output, manifest, job, path = tiny_run
    lines = (path / "intrinsic.csv").read_text().splitlines()
    values = lines[1].split(",")
    values[4] = "nan"
    lines[1] = ",".join(values)
    (path / "intrinsic.csv").write_text("\n".join(lines) + "\n")
    assert not completed(output, job, manifest)


def test_missing_trigger_means_are_missing_not_zero(tiny_run):
    _, _, job, path = tiny_run
    rows = windows(path, job)
    for row in rows:
        if row["count"] == 0:
            assert row["mean_raw"] is None


def test_partial_analysis_keeps_missing_contrasts_and_denominators(tiny_run):
    output, manifest, job, path = tiny_run
    result = analyze(output, manifest)
    assert result["complete_jobs"] == 1 and result["missing_jobs"] == 21
    assert readiness(output, manifest)["11"]["baseline_ready"] is False
    from rltv.compare import read_csv
    contrasts = read_csv(output / "analysis" / "contrasts.csv")
    assert contrasts[0]["dqn_C_minus_D_success_auc"] == ""
    assert all(r["completed"] == "0" for r in read_csv(output / "analysis" / "by_condition.csv"))
    assert "SMOKE" in (output / "analysis" / "REPORT.md").read_text()


def test_changed_rnd_target_is_not_accepted(tmp_path):
    import torch
    manifest = make_manifest(sizes=(11,), seeds=(501,), smoke=True)
    job = next(j for j in manifest["jobs"] if j["phase"] == "pilot" and j["method"] == "rnd" and j["condition"] == "A")
    path = tmp_path / "rnd"
    train(config_from_dict(job["config"]), path)
    validate_run(path, job, manifest)
    checkpoint = torch.load(path / "policy.pt", weights_only=True)
    checkpoint["rnd"]["target.0.weight"][0, 0] += 1
    torch.save(checkpoint, path / "policy.pt")
    with pytest.raises(AssertionError):
        validate_run(path, job, manifest)


def test_parallel_rnd_resume_audits_are_deterministic(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    manifest = make_manifest(sizes=(11,), seeds=(501,), smoke=True)
    job = next(j for j in manifest["jobs"] if j["phase"] == "pilot" and j["method"] == "rnd" and j["condition"] == "A")
    path = tmp_path / "rnd"
    train(config_from_dict(job["config"]), path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        summaries = list(pool.map(lambda _: validate_run(path, job, manifest), range(12)))
    assert all(r["_target_fixed"] for r in summaries)


@pytest.mark.parametrize("method", ["icm", "rnd"])
def test_actual_probe_outputs_validate(tmp_path, method):
    if method == "icm":
        from rltv.probe_icm import run_probe
    else:
        from rltv.probe_rnd import run_probe
    path = tmp_path / method
    run_probe(path, updates=1)
    validate_run(path, {"kind": "probe", "updates": 1}, {})


def test_extension_reuses_old_runs_and_only_adds_primary_seeds(tmp_path, monkeypatch):
    from rltv.extend_study import build_extension
    manifest = make_manifest(sizes=(11,), seeds=(501,), smoke=True)
    save(tmp_path / "manifest.json", manifest)
    for job in manifest["jobs"]:
        directory = tmp_path / "runs" / job["name"]
        directory.mkdir(parents=True)
        save(directory / "attempt_0001.json", {"number": 1, "path": str((directory / "attempt_0001").relative_to(tmp_path)), "status": "complete"})
    monkeypatch.setattr("rltv.extend_study.validate_run", lambda *args: None)
    result = build_extension(tmp_path, total_seeds=2)
    assert result["extension"]["referenced_jobs"] == 22
    added = [j for j in result["jobs"] if "reference" not in j]
    assert len(added) == 9
    assert all(j["phase"] == "primary" and j["seed"] == 502 for j in added)
    assert result["extension"]["new_training_steps"] == 144
    assert result["seeds"] == [501, 502]
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest


def test_extension_refuses_active_or_changed_source(tmp_path):
    from rltv.extend_study import build_extension
    (tmp_path / ".batch.lock").touch()
    with pytest.raises(ValueError, match="locked"):
        build_extension(tmp_path)
    (tmp_path / ".batch.lock").unlink()
    manifest = make_manifest(sizes=(11,), seeds=(501,), smoke=True)
    manifest["source_sha256"] = {}
    save(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="source differs"):
        build_extension(tmp_path)


def test_invalid_referenced_run_is_never_retrained(tmp_path, monkeypatch):
    manifest = make_manifest(sizes=(11,), seeds=(501,), smoke=True)
    job = manifest["jobs"][0]
    job["reference"] = str(tmp_path / "missing_original")
    monkeypatch.setattr("rltv.overnight.subprocess.Popen", lambda *a, **k: pytest.fail("must not overwrite source run"))
    assert "invalid source" in Scheduler(tmp_path, manifest, 1, retry=True).execute(job)[1]
    assert not (tmp_path / "runs").exists()
