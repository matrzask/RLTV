"""Frozen, restartable overnight curiosity study. Run --help for options."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from rltv.env import GridWorld
from rltv.train import config_from_dict, _git_metadata

ROOT = Path(__file__).resolve().parents[2]
PHASES = ("probes", "pilot", "primary", "controls")


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def source_hashes():
    names = ("train", "dqn", "icm", "rnd", "curiosity", "env", "mazes", "evaluate", "probe_icm", "probe_rnd")
    return {name: hashlib.sha256((Path(__file__).parent / f"{name}.py").read_bytes()).hexdigest() for name in names}


def make_manifest(sizes=(11, 15), seeds=(501, 502, 503), steps=100000,
                  epsilon_decay=60000, smoke=False, probes=True):
    if not sizes or len(set(sizes)) != len(sizes) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("sizes and seeds must be nonempty and unique")
    if min(seeds) < 0 or {401, 402} & set(seeds) or steps <= 0 or epsilon_decay <= 0:
        raise ValueError("Require positive budgets and nonnegative final seeds separate from pilots 401/402")
    jobs, layouts, shared = [], {}, {}
    if probes and not smoke:
        jobs.extend({"name": f"probe_{method}", "phase": "probes", "kind": "probe", "method": method,
                     "updates": 1000} for method in ("icm", "rnd"))
    pilot_seeds = (401,) if smoke else (401, 402)
    for size in sizes:
        for method in ("dqn", "icm", "rnd"):
            data = json.loads((ROOT / "configs" / f"{method}_pilot.json").read_text(encoding="utf-8"))
            data.update(total_steps=16 if smoke else steps, evaluation_interval=16 if smoke else 10000)
            data["agent"]["epsilon_decay_steps"] = epsilon_decay
            data["environment"].update(maze="branching", height=size, width=size, maze_seed=17,
                                       goal_distance=2 * (size - 1), condition="A")
            if smoke:
                data.update(evaluation_episodes=1, final_evaluation_episodes=1)
                data["agent"].update(hidden_size=16, batch_size=4, learning_starts=4, train_frequency=1)
                if method != "dqn":
                    data[method].update(hidden_size=16, feature_size=8)
            env = GridWorld(config_from_dict(data).environment)
            layouts[str(size)] = list(env.layout)
            if len(env.shortest_path()) > env.config.max_steps:
                raise ValueError("Goal path exceeds episode horizon")
            env.close()
            common = {key: value for key, value in asdict(config_from_dict(data)).items()
                      if key not in ("method", "icm", "rnd")}
            if size in shared and common != shared[size]:
                raise ValueError("Method templates disagree on shared settings")
            shared[size] = common
            cells = [("pilot", "A", seed) for seed in pilot_seeds]
            # Confirm bonus behavior in C/D without using final seeds or tuning their contrast.
            if method != "dqn":
                cells.extend(("pilot", condition, 401) for condition in "CD")
            cells.extend(("primary", condition, seed) for condition in "ACD" for seed in seeds)
            cells.extend(("controls", condition, seeds[0]) for condition in "BE")
            for phase, condition, seed in cells:
                config = asdict(config_from_dict({**data, "seed": seed,
                    "environment": {**data["environment"], "condition": condition}}))
                jobs.append({"name": f"{phase}_{size}_{method}_{condition}_seed{seed}", "phase": phase,
                             "kind": "train", "size": size, "method": method, "condition": condition,
                             "seed": seed, "config": config})
    jobs.sort(key=lambda j: (PHASES.index(j["phase"]), j.get("size", 0), j["name"]))
    return {"schema": 1, "smoke": smoke, "sizes": list(sizes), "seeds": list(seeds),
            "layouts": layouts, "jobs": jobs, "source_sha256": source_hashes(), "git": _git_metadata(),
            "training_steps": sum(j["config"]["total_steps"] for j in jobs if j["kind"] == "train"),
            "scope": "exploratory fixed-settings study; no automatic tuning; failed readiness remains visible"}


def latest_attempt(output, job):
    if "reference" in job:
        return {"number": 0, "path": job["reference"], "status": "complete", "imported": True}
    records = sorted((output / "runs" / job["name"]).glob("attempt_*.json"))
    if not records:
        return None
    return json.loads(records[-1].read_text(encoding="utf-8"))


def validate_run(path, job, manifest):
    """Check actual results against the immutable specification before trusting them."""
    if job["kind"] == "probe":
        from rltv.compare import read_csv
        config = json.loads((path / "config.json").read_text())
        rows = read_csv(path / "final.csv")
        if config["updates"] != job["updates"] or len(rows) != 9 or not (path / "probe.png").is_file():
            raise ValueError("Incomplete probe")
        import math
        if any(not math.isfinite(float(v)) for r in rows for k, v in r.items() if k != "condition"):
            raise ValueError("Nonfinite probe result")
        return None
    summary = json.loads((path / "summary.json").read_text())
    metadata = json.loads((path / "config.json").read_text())
    if (summary["status"] != "complete" or summary["training_steps"] != job["config"]["total_steps"]
            or any(summary[k] != job[k] for k in ("method", "condition", "seed"))
            or asdict(config_from_dict(metadata["config"])) != job["config"]
            or metadata["environment_details"]["layout"] != manifest["layouts"][str(job["size"])]) :
        raise ValueError("Mismatched or incomplete run")
    if not (path / "policy.pt").is_file():
        raise ValueError("Missing checkpoint")
    with (path / "evaluations.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    interval, total = job["config"]["evaluation_interval"], job["config"]["total_steps"]
    expected = sorted(set([0, total, *range(interval, total + 1, interval)]))
    if [int(r["step"]) for r in rows] != expected:
        raise ValueError("Incomplete evaluation curve")
    import math
    if any(not math.isfinite(float(r["success_rate"])) or not 0 <= float(r["success_rate"]) <= 1 for r in rows):
        raise ValueError("Invalid success metric")
    if float(rows[-1]["success_rate"]) != summary["final_evaluation"]["success_rate"]:
        raise ValueError("Summary/curve mismatch")
    area = sum((int(b["step"]) - int(a["step"])) *
               (float(a["success_rate"]) + float(b["success_rate"])) / 2
               for a, b in zip(rows, rows[1:])) / total
    if not math.isclose(area, summary["normalized_success_auc"], rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("Summary AUC does not match the recorded learning curve")
    if not all(math.isfinite(float(summary[k])) for k in
               ("normalized_success_auc", "training_seconds", "evaluation_seconds", "wall_seconds")):
        raise ValueError("Invalid summary metric")
    if job["method"] != "dqn":
        from rltv.overnight_analysis import windows, audit_target
        summary["_curiosity_windows"] = windows(path, job)
        summary["_target_fixed"] = audit_target(path) if job["method"] == "rnd" else None
    return summary


def completed(output, job, manifest):
    attempt = latest_attempt(output, job)
    if attempt is None:
        return False
    try:
        validate_run(output / attempt["path"], job, manifest)
        return True
    except Exception:
        return False


def readiness(output, manifest):
    results = {}
    for size in manifest["sizes"]:
        jobs = [j for j in manifest["jobs"] if j["phase"] == "pilot" and j.get("size") == size
                and j["method"] == "dqn" and j["condition"] == "A"]
        successes = []
        for job in jobs:
            if completed(output, job, manifest):
                attempt = latest_attempt(output, job)
                successes.append(validate_run(output / attempt["path"], job, manifest)["final_evaluation"]["success_rate"])
        results[str(size)] = {"baseline_ready": bool(jobs) and len(successes) == len(jobs) and min(successes) >= 0.8,
                              "expected_seeds": len(jobs), "completed_seeds": len(successes), "success_rates": successes}
    return results


class Scheduler:
    def __init__(self, output, manifest, workers, retry=False):
        self.output, self.manifest, self.workers, self.retry = output, manifest, workers, retry
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.children = set()

    def execute(self, job):
        if self.stop.is_set():
            return job["name"], "cancelled"
        if completed(self.output, job, self.manifest):
            return job["name"], "complete (reused)"
        if "reference" in job:
            return job["name"], "invalid source reference (restore source results; never overwritten)"
        previous = latest_attempt(self.output, job)
        if previous is not None and not self.retry:
            return job["name"], "failed/incomplete (use --retry-failed)"
        directory = self.output / "runs" / job["name"]
        directory.mkdir(parents=True, exist_ok=True)
        number = 1 if previous is None else previous["number"] + 1
        stem = f"attempt_{number:04d}"
        path = directory / stem
        record_path = directory / f"{stem}.json"
        record = {"number": number, "path": str(path.relative_to(self.output)), "status": "running",
                  "started": time.time(), "restart": previous is not None}
        save(record_path, record)
        if job["kind"] == "train":
            command = [sys.executable, "-u", "-m", "rltv.train", "--config",
                       str(self.output / "configs" / f"{job['name']}.json"), "--output", str(path)]
        else:
            command = [sys.executable, "-u", "-m", f"rltv.probe_{job['method']}", "--output", str(path),
                       "--updates", str(job["updates"])]
        print(f"Starting {job['name']} ({stem})", flush=True)
        try:
            with (directory / f"{stem}.log").open("w", encoding="utf-8") as log:
                with self.lock:
                    if self.stop.is_set():
                        raise InterruptedError("Batch interrupted")
                    child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    self.children.add(child)
                code = child.wait()
                with self.lock:
                    self.children.discard(child)
            if code:
                raise RuntimeError(f"Process exit {code}; see {stem}.log")
            validate_run(path, job, self.manifest)
            record.update(status="complete", exit_code=code)
        except Exception as error:
            record.update(status="interrupted" if self.stop.is_set() else "failed", error=str(error))
        record["finished"] = time.time()
        save(record_path, record)
        return job["name"], record["status"]

    def phase(self, phase):
        jobs = [j for j in self.manifest["jobs"] if j["phase"] == phase]
        pool = ThreadPoolExecutor(max_workers=self.workers)
        futures = [pool.submit(self.execute, job) for job in jobs]
        results = []
        try:
            for future in as_completed(futures):
                name, status = future.result()
                results.append({"name": name, "status": status})
                print(f"[{phase} {len(results)}/{len(jobs)}] {name}: {status}", flush=True)
                save(self.output / "status.json", {"phase": phase, "phase_results": results,
                    "workers": self.workers, "updated": time.time(), "readiness": readiness(self.output, self.manifest)})
        except KeyboardInterrupt:
            self.stop.set()
            for future in futures:
                future.cancel()
            with self.lock:
                for child in self.children:
                    child.terminate()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/overnight"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--epsilon-decay", type=int)
    parser.add_argument("--smoke", action="store_true", help="Tiny pipeline check; no scientific interpretation")
    parser.add_argument("--skip-probes", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip validated complete runs; preserve failed attempts")
    parser.add_argument("--retry-failed", action="store_true", help="With --resume, restart failed attempts from scratch")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--strict-readiness", action="store_true", help="Stop before final runs if DQN pilot gate fails")
    args = parser.parse_args()
    if args.workers < 1 or (args.retry_failed and not args.resume):
        parser.error("Require positive workers; --retry-failed requires --resume")
    output = args.output.resolve()
    if args.resume or args.analyze_only:
        if any(v is not None for v in (args.sizes, args.seeds, args.steps, args.epsilon_decay)) or args.smoke or args.skip_probes:
            parser.error("Existing manifests freeze training options; use only operational flags when resuming/analyzing")
        manifest = json.loads((output / "manifest.json").read_text())
        if not args.analyze_only and manifest["source_sha256"] != source_hashes():
            parser.error("Training/probe source changed since preparation; use a fresh output directory")
        for job in manifest["jobs"]:
            if job["kind"] == "train" and json.loads((output / "configs" / f"{job['name']}.json").read_text()) != job["config"]:
                parser.error(f"Frozen config was edited: {job['name']}")
    else:
        manifest = make_manifest(tuple(args.sizes or (11, 15)),
            tuple(args.seeds or ((501,) if args.smoke else (501, 502, 503))),
            args.steps if args.steps is not None else 100000,
            args.epsilon_decay if args.epsilon_decay is not None else 60000,
            args.smoke, not args.skip_probes)
        manifest["initial_workers"] = args.workers
        output.mkdir(parents=True, exist_ok=False)
        (output / "configs").mkdir()
        for job in manifest["jobs"]:
            if job["kind"] == "train":
                save(output / "configs" / f"{job['name']}.json", job["config"])
        save(output / "manifest.json", manifest)
    count = sum(j["kind"] == "train" for j in manifest["jobs"])
    print(f"{'SMOKE: ' if manifest['smoke'] else ''}{count} training runs, {manifest['training_steps']:,} steps; output={output}", flush=True)
    if args.prepare_only:
        return
    lock_path = output / ".batch.lock"
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        parser.error("Batch lock exists. Check for an active runner; remove only a confirmed stale .batch.lock")
    os.close(descriptor)
    lock_path.write_text(json.dumps({"pid": os.getpid(), "started": time.time()}))
    with (output / "execution_history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"started": time.time(), "workers": args.workers,
            "resume": args.resume, "retry_failed": args.retry_failed, "analyze_only": args.analyze_only}) + "\n")
    interrupted, stopped = False, False
    try:
        if not args.analyze_only:
            scheduler = Scheduler(output, manifest, args.workers, args.retry_failed)
            try:
                for phase in PHASES:
                    scheduler.phase(phase)
                    if phase == "pilot":
                        gates = readiness(output, manifest)
                        print(f"Baseline readiness: {json.dumps(gates)}", flush=True)
                        if not all(g["baseline_ready"] for g in gates.values()):
                            print("Unready layouts remain explicitly exploratory stress tests.", flush=True)
                            if args.strict_readiness:
                                stopped = True
                                break
            except KeyboardInterrupt:
                interrupted = True
                print("Interrupted; child processes stopped. Complete runs are reusable.", flush=True)
        from rltv.overnight_analysis import analyze
        result = analyze(output, manifest)
        save(output / "status.json", {**result, "interrupted": interrupted, "stopped_at_gate": stopped,
                                       "workers": args.workers, "updated": time.time()})
        print(f"Report: {output / 'analysis' / 'REPORT.md'}", flush=True)
    finally:
        lock_path.unlink(missing_ok=True)
    if interrupted or stopped or result["complete_jobs"] != result["expected_jobs"] or result["invalid_jobs"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
