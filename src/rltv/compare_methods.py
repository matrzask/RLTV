"""Compare a completed ICM batch with its matched DQN baseline."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rltv.compare import CONDITIONS, read_csv, write_csv
from rltv.train import config_from_dict


def mean(rows, field):
    values = [float(row[field]) for row in rows if row[field] not in (None, "")]
    return float(np.mean(values)) if values else None


def compare_batches(dqn, icm, output):
    dqn, icm, output = Path(dqn), Path(icm), Path(output)
    manifests = [json.loads((root / "manifest.json").read_text()) for root in (dqn, icm)]
    configs = [asdict(config_from_dict(manifest["config"])) for manifest in manifests]
    if configs[0]["method"] != "dqn" or configs[1]["method"] != "icm":
        raise ValueError("Expected DQN and ICM batches, respectively")
    if manifests[0]["seeds"] != manifests[1]["seeds"]:
        raise ValueError("Training seed lists must match")
    shared = [{key: value for key, value in config.items() if key not in ("method", "icm")} for config in configs]
    if shared[0] != shared[1]:
        raise ValueError("Shared training and environment settings must match")
    tables = [read_csv(root / "per_seed.csv") for root in (dqn, icm)]
    seeds = manifests[0]["seeds"]
    expected_keys = {(condition, str(seed)) for condition in CONDITIONS for seed in seeds}
    for table in tables:
        if len(table) != len(expected_keys) or {(r["condition"], r["seed"]) for r in table} != expected_keys:
            raise ValueError("Incomplete or duplicate per-seed result table")
    output.mkdir(parents=True, exist_ok=False)
    provenance = {"dqn_batch": str(dqn.resolve()), "icm_batch": str(icm.resolve()),
                  "seeds": seeds, "shared_config": shared[0], "icm": configs[1]["icm"]}
    (output / "sources.json").write_text(json.dumps(provenance, indent=2))
    combined = [{"method": method, **row} for method, table in zip(("dqn", "icm"), tables) for row in table]
    write_csv(output / "per_seed.csv", combined)
    aggregates = []
    for condition in CONDITIONS:
        row = {"condition": condition, "name": CONDITIONS[condition]}
        for method in ("dqn", "icm"):
            group = [r for r in combined if r["condition"] == condition and r["method"] == method]
            for metric in ("final_success", "normalized_success_auc", "final_triggers_per_100_steps",
                           "final_near_distractor_fraction", "late_training_triggers_per_100_steps"):
                row[f"{method}_{metric}"] = mean(group, metric)
        row["icm_minus_dqn_final_success"] = row["icm_final_success"] - row["dqn_final_success"]
        row["icm_minus_dqn_auc"] = row["icm_normalized_success_auc"] - row["dqn_normalized_success_auc"]
        aggregates.append(row)
    write_csv(output / "by_condition.csv", aggregates)
    contrasts = []
    for seed in seeds:
        row = {"seed": seed}
        for method in ("dqn", "icm"):
            group = {r["condition"]: r for r in combined if r["method"] == method and int(r["seed"]) == seed}
            for metric in ("final_success", "normalized_success_auc"):
                row[f"{method}_C_minus_D_{metric}"] = float(group["C"][metric]) - float(group["D"][metric])
        for metric in ("final_success", "normalized_success_auc"):
            row[f"difference_of_contrasts_{metric}"] = row[f"icm_C_minus_D_{metric}"] - row[f"dqn_C_minus_D_{metric}"]
        contrasts.append(row)
    write_csv(output / "primary_contrast.csv", contrasts)
    diagnostics = intrinsic_summary(icm, seeds, configs[1]["total_steps"])
    write_csv(output / "intrinsic_windows.csv", diagnostics)
    auxiliary = []
    for condition in CONDITIONS:
        for seed in seeds:
            updates = read_csv(icm / f"icm_{condition}_seed{seed}" / "auxiliary.csv")
            for window in ("early", "late"):
                group = [r for r in updates if (int(r["step"]) <= 0.2 * configs[1]["total_steps"] if window == "early"
                                               else int(r["step"]) > 0.8 * configs[1]["total_steps"])]
                auxiliary.append({"condition": condition, "seed": seed, "window": window,
                    "updates": len(group), **{metric: mean(group, metric) for metric in (
                        "icm_forward_loss", "icm_inverse_loss", "icm_inverse_accuracy", "icm_feature_variance")}})
    write_csv(output / "auxiliary_windows.csv", auxiliary)
    plot_batches(dqn, icm, output, seeds)
    plot_intrinsic(icm, output, seeds, configs[1]["total_steps"])
    print(json.dumps({"conditions": aggregates, "contrasts": contrasts}, indent=2))


def intrinsic_summary(root, seeds, horizon):
    rows = []
    for condition in CONDITIONS:
        for seed in seeds:
            transitions = read_csv(root / f"icm_{condition}_seed{seed}" / "intrinsic.csv")
            for window in ("early", "late"):
                selected = [r for r in transitions if (int(r["step"]) <= 0.2 * horizon if window == "early"
                                                       else int(r["step"]) > 0.8 * horizon)]
                for trigger in (0, 1):
                    group = [r for r in selected if int(r["valid_trigger"]) == trigger]
                    rows.append({"condition": condition, "seed": seed, "window": window,
                        "valid_trigger": trigger, "count": len(group),
                        **{metric: mean(group, metric) for metric in ("raw", "scaled", "weighted", "scale", "clipped")}})
    return rows


def plot_batches(dqn, icm, output, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, (condition, name) in zip(axes.flat, CONDITIONS.items()):
        for root, method, label, color in ((dqn, "dqn", "DQN", "tab:blue"), (icm, "icm", "DQN + ICM", "tab:orange")):
            curves = [read_csv(root / f"{method}_{condition}_seed{seed}" / "evaluations.csv") for seed in seeds]
            steps = [int(row["step"]) for row in curves[0]]
            values = np.array([[float(row["success_rate"]) for row in curve] for curve in curves])
            axis.plot(steps, values.mean(axis=0), marker="o", color=color, label=label)
            axis.fill_between(steps, values.min(axis=0), values.max(axis=0), color=color, alpha=0.15)
        axis.set(title=f"{condition}: {name}", xlabel="Training environment steps", ylabel="Greedy success", ylim=(-0.05, 1.05))
        axis.grid(alpha=0.2)
        axis.legend()
    axis = axes.flat[-1]
    for root, method, label, color, offset in ((dqn, "dqn", "DQN", "tab:blue", -0.15), (icm, "icm", "DQN + ICM", "tab:orange", 0.15)):
        table = read_csv(root / "per_seed.csv")
        for i, condition in enumerate(CONDITIONS):
            values = [float(r["final_triggers_per_100_steps"]) for r in table if r["condition"] == condition]
            axis.bar(i + offset, np.mean(values), width=0.3, color=color, label=label if i == 0 else None)
            axis.scatter([i + offset] * len(values), values, color="black", s=12)
    axis.set_xticks(range(5), list(CONDITIONS))
    axis.set(title="Final evaluation distractor interactions", xlabel="Condition", ylabel="Valid triggers per 100 steps")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.suptitle("DQN versus DQN + ICM: equal training budgets; bands show training seed ranges")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)


def plot_intrinsic(root, output, seeds, horizon):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, (condition, name) in zip(axes.flat, CONDITIONS.items()):
        for seed in seeds:
            rows = read_csv(root / f"icm_{condition}_seed{seed}" / "intrinsic.csv")
            for trigger, color in ((0, "tab:blue"), (1, "tab:red")):
                points = []
                for start in range(0, horizon, 1000):
                    group = [r for r in rows if start < int(r["step"]) <= start + 1000 and int(r["valid_trigger"]) == trigger]
                    if group:
                        points.append((start + 500, mean(group, "raw")))
                if points:
                    axis.plot(*zip(*points), color=color, alpha=0.65, marker=".",
                              linestyle="-" if seed == seeds[0] else "--",
                              label=("Trigger" if trigger else "Non-trigger") if seed == seeds[0] else None)
        axis.set(title=f"{condition}: {name}", xlabel="Training step (1,000-step bins)", ylabel="Mean raw ICM bonus")
        axis.legend()
        axis.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, 0.9, "Solid: first training seed\nDashed: second training seed\n\nOnly bins containing a matching transition\nare plotted. No triggers means missing,\nnot a zero trigger bonus.", va="top")
    fig.tight_layout()
    fig.savefig(output / "intrinsic.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dqn", type=Path, required=True)
    parser.add_argument("--icm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare_batches(args.dqn, args.icm, args.output)


if __name__ == "__main__":
    main()
