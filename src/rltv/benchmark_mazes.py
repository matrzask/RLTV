"""Sequential no-noise DQN benchmark of maze difficulty and runtime."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from rltv.compare import read_csv, write_csv
from rltv.dqn import QNetwork
from rltv.env import GridWorld, GridWorldConfig
from rltv.train import config_from_dict


def learning_steps(curve, threshold=0.8):
    first = next((int(r["step"]) for r in curve if float(r["success_rate"]) >= threshold), None)
    sustained = next((int(row["step"]) for i, row in enumerate(curve)
                      if all(float(r["success_rate"]) >= threshold for r in curve[i:])), None)
    return first, sustained


def random_walk_probe(environment, episodes=200, seed=900_000):
    """Independent uniform-action exploration reference, not a learned agent."""
    env = GridWorld(environment)
    rng = np.random.default_rng(seed)
    successes, covered = 0, []
    for episode in range(episodes):
        env.reset(seed=seed + episode)
        while True:
            _, _, terminated, truncated, info = env.step(int(rng.integers(env.action_space.n)))
            if terminated or truncated:
                successes += int(terminated)
                covered.append(info["unique_cells"])
                break
    env.close()
    return {"random_episodes": episodes, "random_seed": seed,
            "random_success": successes / episodes, "random_mean_unique_cells": float(np.mean(covered))}


def run_benchmark(output, config, sizes, seeds, maze_seed, steps=None):
    output.mkdir(parents=True, exist_ok=False)
    base = config_from_dict(json.loads(config.read_text(encoding="utf-8")))
    if steps is not None:
        base = replace(base, total_steps=steps)
    if base.method != "dqn":
        raise ValueError("Size benchmark uses extrinsic-only DQN")
    variants = [("classic_9", GridWorldConfig(condition="A", max_steps=base.environment.max_steps))]
    variants.extend((f"branching_{size}", GridWorldConfig(condition="A", maze="branching", height=size,
        width=size, maze_seed=maze_seed, max_steps=base.environment.max_steps)) for size in sizes)
    manifest = {"protocol": "sequential CPU runs; condition A; fixed DQN and horizon; one layout per size",
                "seeds": seeds, "variants": []}
    for label, environment in variants:
        env = GridWorld(environment)
        if len(env.shortest_path()) > environment.max_steps:
            raise ValueError(f"{label}: episode limit makes the goal unreachable")
        resolved = replace(base, environment=environment)
        manifest["variants"].append({"label": label, "config": asdict(resolved), "layout": list(env.layout)})
        env.close()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for variant in manifest["variants"]:
        config_path = output / f"{variant['label']}.json"
        config_path.write_text(json.dumps(variant["config"], indent=2), encoding="utf-8")
        for seed in seeds:
            name = f"{variant['label']}_seed{seed}"
            print(f"Starting {name}", flush=True)
            with (output / f"{name}.log").open("w", encoding="utf-8") as handle:
                subprocess.run([sys.executable, "-m", "rltv.train", "--config", str(config_path),
                    "--seed", str(seed), "--output", str(output / name)], stdout=handle,
                    stderr=subprocess.STDOUT, check=True)
            summary = json.loads((output / name / "summary.json").read_text())
            print(f"Finished {name}: success={summary['final_evaluation']['success_rate']:.0%}, "
                  f"training={summary['training_seconds']:.1f}s, wall={summary['wall_seconds']:.1f}s", flush=True)
    analyze(output)


def analyze(output):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for variant in manifest["variants"]:
        for seed in manifest["seeds"]:
            run = output / f"{variant['label']}_seed{seed}"
            metadata = json.loads((run / "config.json").read_text())
            summary = json.loads((run / "summary.json").read_text())
            expected = asdict(replace(config_from_dict(variant["config"]), seed=seed))
            if asdict(config_from_dict(metadata["config"])) != expected or summary["status"] != "complete":
                raise ValueError(f"Incomplete or mismatched run: {run}")
            if metadata["environment_details"]["layout"] != variant["layout"]:
                raise ValueError(f"Changed geometry: {run}")
            curve = read_csv(run / "evaluations.csv")
            episodes = read_csv(run / "episodes.csv")
            first, sustained = learning_steps(curve)
            geometry = metadata["environment_details"]
            hidden = expected["agent"]["hidden_size"]
            parameters = sum(p.numel() for p in QNetwork(geometry["observation_size"], 5, hidden).parameters())
            rows.append({"maze": variant["label"], "size": geometry["height"], "seed": seed,
                "shortest_path": geometry["shortest_goal_path"], "reachable_cells": geometry["reachable_cells"],
                "observation_size": geometry["observation_size"], "q_parameters": parameters,
                "final_success": summary["final_evaluation"]["success_rate"],
                "success_auc": summary["normalized_success_auc"], "first_80_step": first,
                "sustained_80_step": sustained,
                "first_training_goal": next((int(r["step"]) for r in episodes if int(r["success"]) == 1), None),
                "training_successes": summary["final_evaluation"]["training_successes"],
                "training_steps": summary["training_steps"], "evaluation_steps": summary["evaluation_steps"],
                "training_seconds": summary["training_seconds"], "evaluation_seconds": summary["evaluation_seconds"],
                "wall_seconds": summary["wall_seconds"], "training_steps_per_second": summary["training_steps_per_second"]})
    write_csv(output / "per_seed.csv", rows)
    aggregates = []
    random_rows = []
    for variant in manifest["variants"]:
        group = [r for r in rows if r["maze"] == variant["label"]]
        aggregate = {"maze": variant["label"], **{key: group[0][key] for key in (
            "size", "shortest_path", "reachable_cells", "observation_size", "q_parameters")}}
        for metric in ("final_success", "success_auc", "training_seconds", "evaluation_seconds", "wall_seconds", "training_steps_per_second"):
            for label, fn in (("mean", np.mean), ("min", np.min), ("max", np.max)):
                aggregate[f"{metric}_{label}"] = float(fn([r[metric] for r in group]))
        aggregates.append(aggregate)
        random_rows.append({"maze": variant["label"],
                            **random_walk_probe(config_from_dict(variant["config"]).environment)})
    write_csv(output / "by_maze.csv", aggregates)
    write_csv(output / "random_policy.csv", random_rows)
    plot(output, manifest, rows)
    print(json.dumps(aggregates, indent=2), flush=True)


def plot(output, manifest, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for index, variant in enumerate(manifest["variants"]):
        label = variant["label"]
        curves = [read_csv(output / f"{label}_seed{seed}" / "evaluations.csv") for seed in manifest["seeds"]]
        steps = [int(r["step"]) for r in curves[0]]
        values = np.array([[float(r["success_rate"]) for r in curve] for curve in curves])
        line, = axes[0].plot(steps, values.mean(axis=0), marker="o", label=label)
        axes[0].fill_between(steps, values.min(axis=0), values.max(axis=0), color=line.get_color(), alpha=0.12)
        group = [r for r in rows if r["maze"] == label]
        for offset, row in zip(np.linspace(-0.1, 0.1, len(group)), group):
            axes[1].scatter(index + offset, row["training_seconds"], color=line.get_color())
            axes[2].scatter(index + offset, row["training_steps_per_second"], color=line.get_color())
    axes[0].set(xlabel="Training environment steps", ylabel="Greedy success rate", ylim=(-0.05, 1.05), title="Learning: mean and training seed range")
    axes[0].legend(fontsize=8)
    labels = [v["label"].replace("_", "\n") for v in manifest["variants"]]
    for axis in axes[1:]:
        axis.set_xticks(range(len(labels)), labels)
    axes[1].set(ylabel="Training seconds (evaluation excluded)", title="Training time per seed")
    axes[2].set(ylabel="Training environment steps per second", title="Training throughput per seed")
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(labels), figsize=(3 * len(labels), 4))
    for axis, variant in zip(np.atleast_1d(axes), manifest["variants"]):
        env = GridWorld(config_from_dict(variant["config"]).environment)
        axis.imshow(env.walls, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        for position, text, color in ((env.start, "S", "tab:blue"), (env.goal, "G", "tab:green"), (env.distractor, "T", "tab:purple")):
            axis.text(position[1], position[0], text, ha="center", va="center", color=color, fontsize=11, fontweight="bold")
        axis.set_title(f"{variant['label']}\nGoal path: {len(env.shortest_path())} steps", fontsize=10)
        axis.axis("off")
        env.close()
    fig.tight_layout()
    fig.savefig(output / "layouts.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/dqn_pilot.json"))
    parser.add_argument("--sizes", nargs="+", type=int, default=[9, 11, 15, 19])
    parser.add_argument("--seeds", nargs="+", type=int, default=[401, 402])
    parser.add_argument("--maze-seed", type=int, default=17)
    parser.add_argument("--steps", type=int, help="Common training-step budget for every run")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if args.analyze_only:
        analyze(args.output)
        return
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Require unique sizes and unique nonnegative training seeds")
    run_benchmark(args.output, args.config, args.sizes, args.seeds, args.maze_seed, args.steps)


if __name__ == "__main__":
    main()
