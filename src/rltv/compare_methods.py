"""Compare completed curiosity batches with their matched DQN baseline."""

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


def audit_rnd_targets(root, seeds):
    """Check every saved target against its independently reconstructed initialization."""
    import torch
    from rltv.rnd import RND, RNDConfig
    torch.set_num_threads(1)
    records = []
    for condition in CONDITIONS:
        for seed in seeds:
            path = root / f"rnd_{condition}_seed{seed}" / "policy.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            target_seed = int(np.random.SeedSequence(checkpoint["seed"]).spawn(4)[3].generate_state(1)[0])
            model = RND(checkpoint["observation_size"], RNDConfig(**checkpoint["rnd_config"]), target_seed)
            for name, initial in model.target.state_dict().items():
                torch.testing.assert_close(checkpoint["rnd"][f"target.{name}"], initial, rtol=0, atol=0)
            records.append({"condition": condition, "seed": seed, "target_unchanged": True})
    return records


def compare_batches(dqn, icm, output, rnd=None):
    dqn, icm, output = Path(dqn), Path(icm), Path(output)
    roots = {"dqn": dqn, "icm": icm}
    if rnd is not None:
        roots["rnd"] = Path(rnd)
    methods = tuple(roots)
    manifests = [json.loads((root / "manifest.json").read_text()) for root in roots.values()]
    configs = [asdict(config_from_dict(manifest["config"])) for manifest in manifests]
    if [config["method"] for config in configs] != list(methods):
        raise ValueError("Batch methods do not match their supplied roles")
    if any(manifest["seeds"] != manifests[0]["seeds"] for manifest in manifests[1:]):
        raise ValueError("Training seed lists must match")
    shared = [{key: value for key, value in config.items() if key not in ("method", "icm", "rnd")} for config in configs]
    if any(config != shared[0] for config in shared[1:]):
        raise ValueError("Shared training and environment settings must match")
    tables = [read_csv(root / "per_seed.csv") for root in roots.values()]
    seeds = manifests[0]["seeds"]
    expected_keys = {(condition, str(seed)) for condition in CONDITIONS for seed in seeds}
    for table in tables:
        if len(table) != len(expected_keys) or {(r["condition"], r["seed"]) for r in table} != expected_keys:
            raise ValueError("Incomplete or duplicate per-seed result table")
    target_audit = audit_rnd_targets(roots["rnd"], seeds) if "rnd" in roots else None
    output.mkdir(parents=True, exist_ok=False)
    if target_audit is not None:
        write_csv(output / "rnd_target_audit.csv", target_audit)
    provenance = {**{f"{method}_batch": str(root.resolve()) for method, root in roots.items()},
                  "seeds": seeds, "shared_config": shared[0],
                  **{method: config[method] for method, config in zip(methods[1:], configs[1:])}}
    (output / "sources.json").write_text(json.dumps(provenance, indent=2))
    combined = [{"method": method, **row} for method, table in zip(methods, tables) for row in table]
    write_csv(output / "per_seed.csv", combined)
    aggregates = []
    for condition in CONDITIONS:
        row = {"condition": condition, "name": CONDITIONS[condition]}
        for method in methods:
            group = [r for r in combined if r["condition"] == condition and r["method"] == method]
            for metric in ("final_success", "normalized_success_auc", "final_triggers_per_100_steps",
                           "final_near_distractor_fraction", "late_training_triggers_per_100_steps"):
                row[f"{method}_{metric}"] = mean(group, metric)
        for method in methods[1:]:
            row[f"{method}_minus_dqn_final_success"] = row[f"{method}_final_success"] - row["dqn_final_success"]
            row[f"{method}_minus_dqn_auc"] = row[f"{method}_normalized_success_auc"] - row["dqn_normalized_success_auc"]
        aggregates.append(row)
    write_csv(output / "by_condition.csv", aggregates)
    contrasts = []
    for seed in seeds:
        row = {"seed": seed}
        for method in methods:
            group = {r["condition"]: r for r in combined if r["method"] == method and int(r["seed"]) == seed}
            for metric in ("final_success", "normalized_success_auc"):
                row[f"{method}_C_minus_D_{metric}"] = float(group["C"][metric]) - float(group["D"][metric])
        for method in methods[1:]:
            for metric in ("final_success", "normalized_success_auc"):
                row[f"{method}_difference_of_contrasts_{metric}"] = row[f"{method}_C_minus_D_{metric}"] - row[f"dqn_C_minus_D_{metric}"]
        contrasts.append(row)
    write_csv(output / "primary_contrast.csv", contrasts)
    diagnostics = []
    for method in methods[1:]:
        horizon = shared[0]["total_steps"]
        diagnostics.extend({"method": method, **row} for row in intrinsic_summary(roots[method], seeds, horizon, method))
        auxiliary = []
        metrics = (("icm_forward_loss", "icm_inverse_loss", "icm_inverse_accuracy", "icm_feature_variance")
                   if method == "icm" else ("rnd_loss", "rnd_target_variance", "rnd_prediction_variance"))
        for condition in CONDITIONS:
            for seed in seeds:
                updates = read_csv(roots[method] / f"{method}_{condition}_seed{seed}" / "auxiliary.csv")
                for window in ("early", "late"):
                    group = [r for r in updates if (int(r["step"]) <= 0.2 * horizon if window == "early"
                                                   else int(r["step"]) > 0.8 * horizon)]
                    auxiliary.append({"condition": condition, "seed": seed, "window": window,
                        "updates": len(group), **{metric: mean(group, metric) for metric in metrics}})
        write_csv(output / f"{method}_auxiliary_windows.csv", auxiliary)
        plot_intrinsic(roots[method], output, seeds, horizon, method)
    write_csv(output / "intrinsic_windows.csv", diagnostics)
    plot_batches(dqn, icm, output, seeds, rnd)
    print(json.dumps({"conditions": aggregates, "contrasts": contrasts}, indent=2))


def intrinsic_summary(root, seeds, horizon, method="icm"):
    rows = []
    for condition in CONDITIONS:
        for seed in seeds:
            transitions = read_csv(root / f"{method}_{condition}_seed{seed}" / "intrinsic.csv")
            for window in ("early", "late"):
                selected = [r for r in transitions if (int(r["step"]) <= 0.2 * horizon if window == "early"
                                                       else int(r["step"]) > 0.8 * horizon)]
                for trigger in (0, 1):
                    group = [r for r in selected if int(r["valid_trigger"]) == trigger]
                    rows.append({"condition": condition, "seed": seed, "window": window,
                        "valid_trigger": trigger, "count": len(group),
                        **{metric: mean(group, metric) for metric in ("raw", "scaled", "weighted", "scale", "clipped")}})
    return rows


def plot_batches(dqn, icm, output, seeds, rnd=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    batches = [(dqn, "dqn", "DQN", "tab:blue"), (icm, "icm", "DQN + ICM", "tab:orange")]
    if rnd is not None:
        batches.append((Path(rnd), "rnd", "DQN + RND", "tab:green"))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, (condition, name) in zip(axes.flat, CONDITIONS.items()):
        for root, method, label, color in batches:
            curves = [read_csv(root / f"{method}_{condition}_seed{seed}" / "evaluations.csv") for seed in seeds]
            steps = [int(row["step"]) for row in curves[0]]
            values = np.array([[float(row["success_rate"]) for row in curve] for curve in curves])
            axis.plot(steps, values.mean(axis=0), marker="o", color=color, label=label)
            axis.fill_between(steps, values.min(axis=0), values.max(axis=0), color=color, alpha=0.15)
        axis.set(title=f"{condition}: {name}", xlabel="Training environment steps", ylabel="Greedy success", ylim=(-0.05, 1.05))
        axis.grid(alpha=0.2)
        axis.legend()
    axis = axes.flat[-1]
    for (root, method, label, color), offset in zip(batches, np.linspace(-0.25, 0.25, len(batches))):
        table = read_csv(root / "per_seed.csv")
        for i, condition in enumerate(CONDITIONS):
            values = [float(r["final_triggers_per_100_steps"]) for r in table if r["condition"] == condition]
            axis.bar(i + offset, np.mean(values), width=0.22, color=color, label=label if i == 0 else None)
            axis.scatter([i + offset] * len(values), values, color="black", s=12)
    axis.set_xticks(range(5), list(CONDITIONS))
    axis.set(title="Final evaluation distractor interactions", xlabel="Condition", ylabel="Valid triggers per 100 steps")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.suptitle("DQN curiosity comparison: equal training budgets; bands show training seed ranges")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)


def plot_intrinsic(root, output, seeds, horizon, method="icm"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, (condition, name) in zip(axes.flat, CONDITIONS.items()):
        for seed in seeds:
            rows = read_csv(root / f"{method}_{condition}_seed{seed}" / "intrinsic.csv")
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
        axis.set(title=f"{condition}: {name}", xlabel="Training step (1,000-step bins)", ylabel=f"Mean raw {method.upper()} bonus")
        axis.legend()
        axis.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, 0.9, "Solid: first training seed\nDashed: second training seed\n\nOnly bins containing a matching transition\nare plotted. No triggers means missing,\nnot a zero trigger bonus.", va="top")
    fig.tight_layout()
    fig.savefig(output / ("intrinsic.png" if method == "icm" else f"{method}_intrinsic.png"), dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dqn", type=Path, required=True)
    parser.add_argument("--icm", type=Path, required=True)
    parser.add_argument("--rnd", type=Path, help="Include a matched RND batch")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare_batches(args.dqn, args.icm, args.output, args.rnd)


if __name__ == "__main__":
    main()
