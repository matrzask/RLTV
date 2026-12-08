"""Run a matched DQN, ICM, or RND batch across all noise conditions."""

import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rltv.train import config_from_dict


CONDITIONS = {"A": "No noise", "B": "Persistent random", "C": "Triggered learnable",
              "D": "Triggered random", "E": "Random pattern library"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_one(output, condition, seed, method="dqn"):
    name = f"{method}_{condition}_seed{seed}"
    command = [sys.executable, "-m", "rltv.train", "--config", str(output / "batch_config.json"),
               "--condition", condition, "--seed", str(seed), "--output", str(output / name)]
    print(f"Starting {name}", flush=True)
    with (output / f"{name}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    print(f"Finished {name}: exit {result.returncode}", flush=True)
    return name, result.returncode


def analyze(output):
    """Use training runs as independent units; retain individual seed metrics."""
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    expected = asdict(config_from_dict(manifest["config"]))
    method = expected["method"]
    rows, curves = [], {}
    for condition in CONDITIONS:
        for seed in manifest["seeds"]:
            run = output / f"{method}_{condition}_seed{seed}"
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            metadata = json.loads((run / "config.json").read_text(encoding="utf-8"))
            expected_run = {**expected, "seed": seed,
                            "environment": {**expected["environment"], "condition": condition}}
            if asdict(config_from_dict(metadata["config"])) != expected_run or summary["status"] != "complete":
                raise ValueError(f"Incomplete or mismatched run: {run}")
            evaluation = summary["final_evaluation"]
            episodes = read_csv(run / "episodes.csv")
            late = [row for row in episodes if int(row["step"]) > 0.8 * summary["training_steps"]]
            late_steps = sum(int(row["steps"]) for row in late)
            late_triggers = sum(int(row["triggers"]) for row in late)
            late_near = sum(float(row["near_distractor_fraction"]) * int(row["steps"]) for row in late)
            rows.append({"condition": condition, "seed": seed,
                         "final_success": evaluation["success_rate"],
                         "normalized_success_auc": summary["normalized_success_auc"],
                         "steps_to_goal": evaluation["steps_to_goal"],
                         "final_triggers_per_100_steps": evaluation["triggers_per_100_steps"],
                         "final_near_distractor_fraction": evaluation["near_distractor_fraction"],
                         "late_training_triggers_per_100_steps": 100 * late_triggers / late_steps if late_steps else None,
                         "late_training_near_fraction": late_near / late_steps if late_steps else None,
                         "training_triggers": sum(int(row["triggers"]) for row in episodes),
                         "training_successes": evaluation["training_successes"],
                         "wall_seconds": summary["wall_seconds"]})
            curves[condition, seed] = read_csv(run / "evaluations.csv")
    write_csv(output / "per_seed.csv", rows)
    aggregates = []
    for condition in CONDITIONS:
        group = [row for row in rows if row["condition"] == condition]
        aggregate = {"condition": condition, "name": CONDITIONS[condition], "training_seeds": len(group)}
        for metric in ("final_success", "normalized_success_auc", "final_triggers_per_100_steps",
                       "late_training_triggers_per_100_steps", "final_near_distractor_fraction"):
            values = [row[metric] for row in group if row[metric] is not None]
            for label, fn in (("mean", np.mean), ("min", np.min), ("max", np.max)):
                aggregate[f"{metric}_{label}"] = float(fn(values)) if values else None
        aggregates.append(aggregate)
    write_csv(output / "by_condition.csv", aggregates)
    contrasts = []
    for seed in manifest["seeds"]:
        learnable = next(row for row in rows if row["condition"] == "C" and row["seed"] == seed)
        random = next(row for row in rows if row["condition"] == "D" and row["seed"] == seed)
        contrasts.append({"seed": seed, "C_minus_D_final_success": learnable["final_success"] - random["final_success"],
                          "C_minus_D_normalized_auc": learnable["normalized_success_auc"] - random["normalized_success_auc"]})
    write_csv(output / "primary_contrast.csv", contrasts)
    plot_comparison(output, manifest["seeds"], rows, curves)
    print(json.dumps({"conditions": aggregates, "C_minus_D": contrasts}, indent=2), flush=True)


def plot_comparison(output, seeds, rows, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = plt.get_cmap("tab10")
    for i, (condition, name) in enumerate(CONDITIONS.items()):
        color = colors(i)
        steps = [int(row["step"]) for row in curves[condition, seeds[0]]]
        values = np.array([[float(row["success_rate"]) for row in curves[condition, seed]] for seed in seeds])
        axes[0, 0].plot(steps, values.mean(axis=0), marker="o", color=color, label=f"{condition}: {name}")
        axes[0, 0].fill_between(steps, values.min(axis=0), values.max(axis=0), color=color, alpha=0.1)
        for seed_index, (seed, series) in enumerate(zip(seeds, values)):
            axes[0, 1].plot(steps, series, color=color, alpha=0.65,
                            linestyle=["-", "--", ":", "-."][seed_index % 4],
                            label=f"Seed {seed}" if i == 0 else None)
        group = [row for row in rows if row["condition"] == condition]
        for offset, row in zip(np.linspace(-0.1, 0.1, len(group)), group):
            axes[1, 0].scatter(i + offset, row["final_success"], color=color, s=50)
            value = row["late_training_triggers_per_100_steps"]
            if value is not None:
                axes[1, 1].scatter(i + offset, value, color=color, s=50)
    axes[0, 0].set(title="Mean evaluation success (band: seed range)", ylabel="Success rate", ylim=(-0.05, 1.05))
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(title="Individual seed learning curves", ylabel="Success rate", ylim=(-0.05, 1.05))
    axes[0, 1].legend(fontsize=8)
    for axis in axes[0]:
        axis.set_xlabel("Training environment steps")
    axes[1, 0].set(title="Final evaluation success by training seed", ylabel="Success rate", ylim=(-0.05, 1.05))
    axes[1, 1].set(title="Late training distractor interactions by seed", ylabel="Valid triggers per 100 steps")
    for axis in axes[1]:
        axis.set_xticks(range(len(CONDITIONS)), list(CONDITIONS))
        axis.set_xlabel("Noise condition")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    method = manifest["config"].get("method", "dqn")
    label = {"dqn": "Extrinsic-only DQN", "icm": "DQN + ICM", "rnd": "DQN + RND"}[method]
    fig.suptitle(f"{label}: {len(seeds)} training seeds per condition")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dqn_pilot.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 102])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if args.analyze_only:
        analyze(args.output)
        return
    if args.workers <= 0 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Require positive workers and unique nonnegative seeds")
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    config = asdict(config_from_dict(raw))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "batch_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.output / "manifest.json").write_text(json.dumps({"config": config, "seeds": args.seeds,
        "conditions": CONDITIONS, "workers": args.workers}, indent=2), encoding="utf-8")
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, args.output, condition, seed, config["method"])
                   for condition in CONDITIONS for seed in args.seeds]
        for future in as_completed(futures):
            name, code = future.result()
            if code:
                failures.append(name)
    if failures:
        raise RuntimeError(f"Failed runs (see logs): {failures}")
    analyze(args.output)


if __name__ == "__main__":
    main()
