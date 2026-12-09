"""Run and analyze a bounded matched DQN/ICM calibration, never final seeds."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rltv.benchmark_mazes import learning_steps
from rltv.compare import read_csv, write_csv
from rltv.train import config_from_dict
from rltv.env import GridWorld

DISPLAY = {"dqn": "DQN", "icm_001": "ICM beta=0.01", "icm_0001": "ICM beta=0.001"}


def configurations(root, decay):
    result = {}
    for label, method, beta in (("dqn", "dqn", None), ("icm_001", "icm", 0.01), ("icm_0001", "icm", 0.001)):
        data = json.loads((root / "configs" / f"{method}_pilot.json").read_text())
        data.update(total_steps=100000, evaluation_interval=5000)
        data["environment"].update(maze="branching", height=11, width=11, maze_seed=17, goal_distance=20)
        data["agent"]["epsilon_decay_steps"] = decay
        if beta is not None:
            data["icm"]["beta"] = beta
        result[label] = asdict(config_from_dict(data))
    return result


def analyze(output):
    manifest = json.loads((output / "manifest.json").read_text())
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for run in manifest["runs"]:
        path = output / run["name"]
        metadata = json.loads((path / "config.json").read_text())
        summary = json.loads((path / "summary.json").read_text())
        assert asdict(config_from_dict(metadata["config"])) == run["config"]
        assert metadata["environment_details"]["layout"] == manifest["layout"]
        assert summary["status"] == "complete"
        curve = read_csv(path / "evaluations.csv")
        episodes = read_csv(path / "episodes.csv")
        first, sustained = learning_steps(curve)
        goals = [int(r["step"]) for r in episodes if int(r["success"])]
        row = {"setting": run["setting"], "seed": run["config"]["seed"],
            "final_success": summary["final_evaluation"]["success_rate"],
            "final_unique_cells": summary["final_evaluation"]["mean_unique_cells"],
            "late_mean_unique_cells": float(np.mean([float(r["unique_cells"]) for r in episodes if int(r["step"]) > 80000])),
            "success_auc": summary["normalized_success_auc"], "first_80_step": first,
            "sustained_80_step": sustained, "first_training_goal": min(goals) if goals else None,
            "training_successes": len(goals), "training_seconds": summary["training_seconds"],
            "wall_seconds": summary["wall_seconds"], "mean_scaled_bonus": None, "clip_fraction": None}
        if run["config"]["method"] == "icm":
            intrinsic = read_csv(path / "intrinsic.csv")
            auxiliary = read_csv(path / "auxiliary.csv")
            assert all(np.isfinite(float(value)) for r in intrinsic + auxiliary for value in r.values())
            row.update(mean_scaled_bonus=float(np.mean([float(r["scaled"]) for r in intrinsic])),
                       clip_fraction=float(np.mean([float(r["clipped"]) for r in intrinsic])))
        rows.append(row)
        color = {"dqn": "tab:blue", "icm_001": "tab:orange", "icm_0001": "tab:green"}[run["setting"]]
        style = "-" if row["seed"] == 401 else "--"
        label = f"{DISPLAY[run['setting']]} seed {row['seed']}"
        steps = [int(r["step"]) for r in curve]
        axes[0, 0].plot(steps, [float(r["success_rate"]) for r in curve], color=color, linestyle=style, label=label)
        axes[0, 1].plot(steps, [int(r["training_successes"]) for r in curve], color=color, linestyle=style, label=label)
        window = 5000
        boundaries = list(range(window, 100001, window))
        coverage = [np.mean([float(r["unique_cells"]) for r in episodes if end-window < int(r["step"]) <= end]) for end in boundaries]
        axes[1, 0].plot(boundaries, coverage, color=color, linestyle=style, label=label)
    aggregates = []
    for i, setting in enumerate(manifest["settings"]):
        group = [r for r in rows if r["setting"] == setting]
        means = {field: float(np.mean([r[field] for r in group])) for field in ("final_success", "success_auc", "training_successes", "training_seconds", "wall_seconds")}
        aggregates.append({"setting": setting, **means})
        axes[1, 1].bar(i, means["training_seconds"], alpha=0.6)
        axes[1, 1].scatter([i-0.05, i+0.05], [r["training_seconds"] for r in group], color="black")
    axes[0, 0].set(title="Frozen greedy success", ylim=(-0.05, 1.05), ylabel="Success rate")
    axes[0, 1].set(title="Training goal discoveries", ylabel="Cumulative successes")
    axes[1, 0].set(title="Exploration coverage", ylabel="Mean unique cells per completed episode")
    axes[1, 1].set(title=f"Training time ({manifest['workers']} concurrent workers)", ylabel="Seconds", xticks=range(len(manifest["settings"])), xticklabels=[DISPLAY[s] for s in manifest["settings"]])
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.set_xlabel("Training steps")
        axis.legend(fontsize=7)
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    write_csv(output / "per_seed.csv", rows)
    write_csv(output / "by_setting.csv", aggregates)
    contrasts = []
    for row in rows:
        if row["setting"] == "dqn":
            continue
        baseline = next(r for r in rows if r["setting"] == "dqn" and r["seed"] == row["seed"])
        contrasts.append({"setting": row["setting"], "seed": row["seed"],
            "icm_minus_dqn_final_success": row["final_success"] - baseline["final_success"],
            "icm_minus_dqn_auc": row["success_auc"] - baseline["success_auc"],
            "training_time_ratio": row["training_seconds"] / baseline["training_seconds"]})
    write_csv(output / "contrasts.csv", contrasts)
    print(json.dumps({"per_seed": rows, "by_setting": aggregates}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/icm_settings_11"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epsilon-decay", type=int, default=20000)
    parser.add_argument("--settings", nargs="+", choices=("dqn", "icm_001", "icm_0001"),
                        default=["dqn", "icm_001", "icm_0001"])
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if args.analyze_only:
        analyze(args.output)
        return
    if args.workers < 1 or args.epsilon_decay < 1:
        parser.error("workers and epsilon-decay must be positive")
    if "dqn" not in args.settings or len(set(args.settings)) != len(args.settings):
        parser.error("Require a DQN control and unique settings")
    root = Path(__file__).resolve().parents[1]
    available = configurations(root, args.epsilon_decay)
    settings = {label: available[label] for label in args.settings}
    runs = []
    for label, config in settings.items():
        for seed in (401, 402):
            runs.append({"name": f"{label}_seed{seed}", "setting": label, "config": {**config, "seed": seed}})
    env = GridWorld(config_from_dict(runs[0]["config"]).environment)
    manifest = {"settings": list(settings), "workers": args.workers, "layout": list(env.layout), "runs": runs,
                "protocol": "condition A; 11x11 seed17; 100k steps; beta-only comparison; fresh runs"}
    env.close()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for run in runs:
        (args.output / f"{run['name']}.json").write_text(json.dumps(run["config"], indent=2), encoding="utf-8")

    def execute(run):
        print(f"Starting {run['name']}", flush=True)
        with (args.output / f"{run['name']}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-m", "rltv.train", "--config",
                str(args.output / f"{run['name']}.json"), "--output", str(args.output / run["name"])],
                cwd=root, stdout=log, stderr=subprocess.STDOUT)
        print(f"Finished {run['name']}: exit={result.returncode}", flush=True)
        return run["name"], result.returncode

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute, run) for run in runs]
        for future in as_completed(futures):
            name, code = future.result()
            if code:
                failures.append(name)
    (args.output / "batch_status.json").write_text(json.dumps({"failures": failures}), encoding="utf-8")
    if failures:
        raise RuntimeError(f"Failed runs retained: {failures}")
    analyze(args.output)


if __name__ == "__main__":
    main()
