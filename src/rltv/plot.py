"""Plot evaluation learning curves from one or more run directories."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for run in args.runs:
        metadata = json.loads((run / "config.json").read_text(encoding="utf-8"))
        with (run / "evaluations.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        config = metadata["config"]
        method = {"dqn": "DQN", "icm": "DQN + ICM", "rnd": "DQN + RND"}[config.get("method", "dqn")]
        environment = config["environment"]
        dimensions = f" {environment.get('maze', 'classic')} {environment.get('height', 9)}x{environment.get('width', 9)}"
        label = f"{method} {environment['condition']}{dimensions} seed {config['seed']}"
        steps = [int(row["step"]) for row in rows]
        axes[0].plot(steps, [float(row["success_rate"]) for row in rows], marker="o", label=label)
        axes[1].plot(steps, [float(row["triggers_per_100_steps"]) for row in rows], marker="o", label=label)
    axes[0].set(ylabel="Greedy evaluation success rate", ylim=(-0.05, 1.05))
    axes[1].set(ylabel="Valid triggers per 100 evaluation steps")
    for axis in axes:
        axis.set_xlabel("Training environment steps")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
