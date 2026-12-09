"""Regenerate the matched 25k DQN/ICM size pilot analysis from raw runs."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rltv.benchmark_mazes import learning_steps
from rltv.compare import read_csv, write_csv
from rltv.train import config_from_dict
from dataclasses import asdict


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "results/icm_maze_pilot"
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for column, size in enumerate((11, 15)):
        for seed in (401, 402):
            reference = None
            for method, color in (("dqn", "tab:blue"), ("icm", "tab:orange")):
                parent = "maze_size_benchmark" if method == "dqn" else "icm_maze_pilot"
                run = root / "results" / parent / f"branching_{size}_seed{seed}"
                summary = json.loads((run / "summary.json").read_text())
                metadata = json.loads((run / "config.json").read_text())
                config = asdict(config_from_dict(metadata["config"]))
                shared = {key: value for key, value in config.items() if key not in ("method", "icm", "rnd")}
                if reference is None:
                    reference = (shared, metadata["environment_details"]["layout"])
                assert reference == (shared, metadata["environment_details"]["layout"]), "Unmatched runs"
                assert summary["status"] == "complete" and summary["training_steps"] == 25000
                curve = read_csv(run / "evaluations.csv")
                first, sustained = learning_steps(curve)
                episodes = read_csv(run / "episodes.csv")
                discoveries = [int(row["step"]) for row in episodes if int(row["success"])]
                intrinsic = read_csv(run / "intrinsic.csv") if method == "icm" else []
                auxiliary = read_csv(run / "auxiliary.csv") if method == "icm" else []
                for record in intrinsic + auxiliary:
                    assert all(np.isfinite(float(value)) for value in record.values()), "Nonfinite diagnostic"
                rows.append({"size": size, "method": method, "seed": seed,
                    "final_success": summary["final_evaluation"]["success_rate"],
                    "success_auc": summary["normalized_success_auc"],
                    "first_80_step": first, "sustained_80_step": sustained,
                    "first_training_goal": min(discoveries) if discoveries else None,
                    "training_successes": len(discoveries),
                    "training_triggers": sum(int(row["triggers"]) for row in episodes),
                    "final_eval_triggers_per_100": summary["final_evaluation"]["triggers_per_100_steps"],
                    "mean_scaled_bonus": float(np.mean([float(r["scaled"]) for r in intrinsic])) if intrinsic else None,
                    "clip_fraction": float(np.mean([float(r["clipped"]) for r in intrinsic])) if intrinsic else None,
                    "training_seconds": summary["training_seconds"],
                    "evaluation_seconds": summary["evaluation_seconds"], "wall_seconds": summary["wall_seconds"]})
                style = "-" if seed == 401 else "--"
                axes[0, column].plot([int(r["step"]) for r in curve],
                    [float(r["success_rate"]) for r in curve], color=color, linestyle=style,
                    marker="o", label=f"{method.upper()} seed {seed}")
        axes[0, column].set(title=f"Branching {size}×{size}, condition A", ylabel="Greedy success",
                           xlabel="Training steps", ylim=(-0.05, 1.05))
        axes[0, column].legend(fontsize=8)
        for index, method in enumerate(("dqn", "icm")):
            times = [r["training_seconds"] for r in rows if r["size"] == size and r["method"] == method]
            axes[1, column].bar(index, np.mean(times), color=("tab:blue", "tab:orange")[index], alpha=0.6)
            axes[1, column].scatter([index - 0.06, index + 0.06], times, color="black", s=20)
        axes[1, column].set(xticks=[0, 1], xticklabels=["DQN", "ICM"], ylabel="Training seconds (evaluation excluded)")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    write_csv(output / "per_seed.csv", rows)
    aggregates = []
    for size in (11, 15):
        groups = {method: [r for r in rows if r["size"] == size and r["method"] == method]
                  for method in ("dqn", "icm")}
        means = {method: {field: float(np.mean([r[field] for r in group]))
                 for field in ("final_success", "success_auc", "training_successes", "training_seconds", "wall_seconds")}
                 for method, group in groups.items()}
        aggregates.append({"size": size,
            **{f"{method}_{field}": value for method, group in means.items() for field, value in group.items()},
            "icm_minus_dqn_final_success": means["icm"]["final_success"] - means["dqn"]["final_success"],
            "icm_minus_dqn_auc": means["icm"]["success_auc"] - means["dqn"]["success_auc"],
            "icm_training_time_ratio": means["icm"]["training_seconds"] / means["dqn"]["training_seconds"]})
    write_csv(output / "by_size.csv", aggregates)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
