"""Manifest-aware analysis of complete and incomplete overnight batches."""

import csv
import json
import math
import os
import threading
from collections import defaultdict
from pathlib import Path

import numpy as np

from rltv.benchmark_mazes import learning_steps
from rltv.compare import read_csv, write_csv
from rltv.overnight import latest_attempt, readiness, validate_run

_AUDIT_LOCK = threading.Lock()


def windows(path, job):
    """Stream transition logs: bounded memory even for a full overnight batch."""
    totals = defaultdict(lambda: defaultdict(float))
    horizon = job["config"]["total_steps"]
    count = 0
    with (path / "intrinsic.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            values = {k: float(v) for k, v in row.items()}
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError("Nonfinite intrinsic metric")
            count += 1
            if int(values["step"]) != count:
                raise ValueError("Incomplete intrinsic transition sequence")
            window = "early" if count <= 0.2 * horizon else "late" if count > 0.8 * horizon else None
            if window:
                group = totals[window, int(values["valid_trigger"])]
                group["count"] += 1
                for key in ("raw", "scaled", "weighted", "scale", "clipped"):
                    group[key] += values[key]
    if count != horizon:
        raise ValueError("Incomplete intrinsic log")
    with (path / "auxiliary.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if not all(math.isfinite(float(v)) for v in row.values()):
                raise ValueError("Nonfinite auxiliary metric")
    rows = []
    for window in ("early", "late"):
        for trigger in (0, 1):
            group = totals[window, trigger]
            n = int(group["count"])
            rows.append({"run": job["name"], "size": job["size"], "phase": job["phase"],
                "method": job["method"], "condition": job["condition"], "seed": job["seed"],
                "window": window, "trigger": trigger, "count": n,
                **{f"mean_{k}": group[k] / n if n else None for k in ("raw", "scaled", "weighted", "scale", "clipped")}})
    return rows


def audit_target(path):
    # Model initialization uses PyTorch's process-global RNG, including fork_rng.
    # Concurrent resume checks must not interleave those temporary seed changes.
    with _AUDIT_LOCK:
        return _audit_target(path)


def _audit_target(path):
    import torch
    from rltv.rnd import RND, RNDConfig
    torch.set_num_threads(1)
    checkpoint = torch.load(path / "policy.pt", map_location="cpu", weights_only=True)
    seed = int(np.random.SeedSequence(checkpoint["seed"]).spawn(4)[3].generate_state(1)[0])
    model = RND(checkpoint["observation_size"], RNDConfig(**checkpoint["rnd_config"]), seed)
    for name, value in model.target.state_dict().items():
        torch.testing.assert_close(checkpoint["rnd"][f"target.{name}"], value, rtol=0, atol=0)
    return True


def write_table(path, rows):
    if rows:
        write_csv(path, rows)
    else:
        path.write_text("", encoding="utf-8")


def analyze(output, manifest):
    output = Path(output)
    target = output / "analysis"
    target.mkdir(exist_ok=True)
    rows, curves, missing, diagnostics, audits, probes = [], {}, [], [], [], []
    complete = 0
    invalid = []
    for job in manifest["jobs"]:
        attempt = latest_attempt(output, job)
        if attempt is None:
            missing.append({"run": job["name"], "reason": "not started"})
            continue
        path = output / attempt["path"]
        try:
            summary = validate_run(path, job, manifest)
            if job["kind"] == "probe":
                probes.append({"method": job["method"], "path": Path(os.path.relpath(path, target)).as_posix(),
                               "final": read_csv(path / "final.csv")})
                complete += 1
                continue
            extra = summary.get("_curiosity_windows", [])
            target_fixed = summary.get("_target_fixed")
            evaluation = read_csv(path / "evaluations.csv")
            first, sustained = learning_steps(evaluation)
            episodes = read_csv(path / "episodes.csv")
            goals = [int(r["step"]) for r in episodes if int(r["success"])]
            late = [r for r in episodes if int(r["step"]) > 0.8 * job["config"]["total_steps"]]
            late_steps = sum(int(r["steps"]) for r in late)
            final = summary["final_evaluation"]
            rows.append({"run": job["name"], "phase": job["phase"], "size": job["size"],
                "cohort": ("original" if job["seed"] in manifest["extension"]["original_seeds"] else "new")
                          if "extension" in manifest and job["phase"] == "primary" else job["phase"],
                "method": job["method"], "condition": job["condition"], "seed": job["seed"],
                "final_success": final["success_rate"], "success_auc": summary["normalized_success_auc"],
                "steps_to_goal": final["steps_to_goal"], "first_80_step": first, "sustained_80_step": sustained,
                "first_training_goal": min(goals) if goals else None, "training_successes": len(goals),
                "final_triggers_per_100": final["triggers_per_100_steps"],
                "final_proximity": final["near_distractor_fraction"], "final_unique_cells": final["mean_unique_cells"],
                "late_training_triggers_per_100": 100 * sum(int(r["triggers"]) for r in late) / late_steps if late_steps else None,
                "training_seconds": summary["training_seconds"], "evaluation_seconds": summary["evaluation_seconds"],
                "wall_seconds": summary["wall_seconds"], "rnd_target_fixed": target_fixed})
            diagnostics.extend(extra)
            if target_fixed is not None:
                audits.append({"run": job["name"], "target_fixed": target_fixed})
            curves[job["name"]] = evaluation
            complete += 1
        except Exception as error:
            missing.append({"run": job["name"], "reason": f"{attempt.get('status')}: {attempt.get('error', '')}; {error}"})
            if attempt.get("status") == "complete":
                invalid.append(job["name"])
    aggregates = []
    for size in manifest["sizes"]:
        for condition in "ACDBE":
            for method in ("dqn", "icm", "rnd"):
                group = [r for r in rows if r["phase"] in ("primary", "controls") and
                         (r["size"], r["condition"], r["method"]) == (size, condition, method)]
                expected = sum(j["phase"] in ("primary", "controls") and
                    (j.get("size"), j.get("condition"), j["method"]) == (size, condition, method) for j in manifest["jobs"])
                aggregate = {"size": size, "condition": condition, "method": method,
                             "completed": len(group), "expected": expected}
                for metric in ("final_success", "success_auc", "final_triggers_per_100", "late_training_triggers_per_100"):
                    values = [r[metric] for r in group if r[metric] is not None]
                    for label, fn in (("mean", np.mean), ("min", np.min), ("max", np.max)):
                        aggregate[f"{metric}_{label}"] = float(fn(values)) if values else None
                aggregates.append(aggregate)
    contrasts = []
    for size in manifest["sizes"]:
        for seed in manifest["seeds"]:
            record = {"size": size, "seed": seed}
            for method in ("dqn", "icm", "rnd"):
                group = {r["condition"]: r for r in rows if r["phase"] == "primary" and
                         (r["size"], r["seed"], r["method"]) == (size, seed, method)}
                for metric in ("final_success", "success_auc"):
                    record[f"{method}_C_minus_D_{metric}"] = group["C"][metric] - group["D"][metric] if {"C", "D"} <= group.keys() else None
            for method in ("icm", "rnd"):
                for metric in ("final_success", "success_auc"):
                    a, b = record[f"{method}_C_minus_D_{metric}"], record[f"dqn_C_minus_D_{metric}"]
                    record[f"{method}_minus_dqn_contrast_{metric}"] = a - b if a is not None and b is not None else None
            contrasts.append(record)
    for name, table in (("per_seed", rows), ("by_condition", aggregates), ("contrasts", contrasts),
                        ("curiosity_windows", diagnostics), ("rnd_target_audit", audits), ("missing", missing)):
        write_table(target / f"{name}.csv", table)
    if "extension" in manifest:
        cohort_rows = []
        for cohort in ("original", "new"):
            for condition in "ACD":
                for method in ("dqn", "icm", "rnd"):
                    group = [r for r in rows if r["cohort"] == cohort and r["condition"] == condition and r["method"] == method]
                    cohort_rows.append({"cohort": cohort, "condition": condition, "method": method,
                        "completed": len(group), "expected": len(manifest["extension"][f"{'original' if cohort == 'original' else 'new'}_seeds"]),
                        **{metric: float(np.mean([r[metric] for r in group])) if group else None
                           for metric in ("final_success", "success_auc")}})
        write_table(target / "by_cohort.csv", cohort_rows)
    gates = readiness(output, manifest)
    save_data = {"expected_jobs": len(manifest["jobs"]), "complete_jobs": complete,
                 "invalid_jobs": invalid, "missing_jobs": len(missing), "readiness": gates,
                 "smoke": manifest["smoke"], "probes": probes}
    (target / "summary.json").write_text(json.dumps(save_data, indent=2), encoding="utf-8")
    plot(target, manifest, rows, curves, aggregates)
    plot_diagnostics(target, manifest, rows, diagnostics)
    lines = ["# Overnight curiosity study", "", "**SMOKE TEST: not scientific results.**" if manifest["smoke"] else
             "Exploratory fixed-settings study; training runs are the independent units.", "",
             f"Completed jobs: **{complete}/{len(manifest['jobs'])}**; missing/failed/invalid: **{len(missing)}**.",
             f"Planned training steps: {manifest['training_steps']:,}. No failed seeds were substituted.", "",
             "## Baseline readiness", ""]
    if "extension" in manifest:
        lines[7:7] = ["## Seed extension", "",
                       "This extends a previously inspected dataset with fixed settings. Original runs are referenced, not copied or retrained.",
                       f"New work: {manifest['extension']['new_training_runs']} runs and {manifest['extension']['new_training_steps']:,} training steps.",
                       "[Original versus new seed results](by_cohort.csv) are reported separately alongside combined results.", ""]
    for size, gate in gates.items():
        lines.append(f"- {size}x{size}: {'baseline ready' if gate['baseline_ready'] else 'unready stress test / incomplete'}; "
                     f"pilot DQN A successes {gate['success_rates']}; {gate['completed_seeds']}/{gate['expected_seeds']} seeds complete.")
    lines += ["", "## Final-study results", "", "Pilot runs are excluded from final aggregates and contrasts.", "",
              "| Size | Condition | Method | Complete | Mean final success | Mean AUC |", "|---|---|---|---|---|---|"]
    for r in aggregates:
        success = "missing" if r["final_success_mean"] is None else f"{r['final_success_mean']:.0%}"
        auc = "missing" if r["success_auc_mean"] is None else f"{r['success_auc_mean']:.3f}"
        lines.append(f"| {r['size']} | {r['condition']} | {r['method']} | {r['completed']}/{r['expected']} | {success} | {auc} |")
    for size in manifest["sizes"]:
        lines += ["", f"![{size}x{size} learning curves](learning_{size}.png)",
                  f"![{size}x{size} distractor behavior](behavior_{size}.png)",
                  f"![{size}x{size} intrinsic rewards](intrinsic_{size}.png)"]
    lines += ["", "## Diagnostics and limits", "",
              "- [Per-seed results](per_seed.csv), [C-minus-D and differences of contrasts](contrasts.csv), [missing/failed runs](missing.csv).",
              "- [Early/late trigger-conditioned bonuses](curiosity_windows.csv): no matching transitions means missing, not zero.",
              "- [RND frozen-target audit](rnd_target_audit.csv). Nonfinite diagnostics or altered targets invalidate a run in this analysis.",
              "- AUC uses the common training horizon. Steps to goal are conditional on success; missing thresholds remain missing.",
              f"- {len(manifest['seeds'])} primary seeds per method/condition. B/E use one seed each and remain exploratory.",
              "- One geometry per size; size, path length and network input width are confounded. Repeated deterministic evaluation episodes are not independent training runs.",
              "- Curiosity uses collection-time replay bonuses. High bonus alone is not evidence of distraction; compare triggers with task progress.",
              "- Concurrent local timings are not controlled hardware benchmarks. Completed checkpoints support evaluation, not exact training resumption.", ""]
    for probe in probes:
        lines.append(f"- [{probe['method'].upper()} controlled classic-maze probe]({probe['path']}/probe.png); numeric results in its final.csv.")
    (target / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {k: v for k, v in save_data.items() if k != "probes"}


def plot(target, manifest, rows, curves, aggregates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"dqn": "tab:blue", "icm": "tab:orange", "rnd": "tab:green"}
    for size in manifest["sizes"]:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for axis, condition in zip(axes.flat, "ACDBE"):
            for method, color in colors.items():
                group = [r for r in rows if r["phase"] in ("primary", "controls") and
                         (r["size"], r["condition"], r["method"]) == (size, condition, method)]
                if not group:
                    continue
                series = [[float(v["success_rate"]) for v in curves[r["run"]]] for r in group]
                steps = [int(v["step"]) for v in curves[group[0]["run"]]]
                values = np.asarray(series)
                for i, line in enumerate(values):
                    axis.plot(steps, line, color=color, alpha=0.25, linestyle=("-", "--", ":")[i % 3])
                axis.plot(steps, values.mean(axis=0), color=color, label=f"{method.upper()} n={len(group)}")
                axis.fill_between(steps, values.min(axis=0), values.max(axis=0), color=color, alpha=0.1)
            axis.set(title=f"Condition {condition}", xlabel="Training steps", ylabel="Greedy success", ylim=(-0.05, 1.05))
            if axis.lines:
                axis.legend(fontsize=8)
            axis.grid(alpha=0.2)
        axis = axes.flat[-1]
        for index, method in enumerate(colors):
            values = [r for r in aggregates if r["size"] == size and r["method"] == method]
            axis.bar(np.arange(5) + (index - 1) * 0.25,
                [r["success_auc_mean"] if r["success_auc_mean"] is not None else np.nan for r in values],
                width=0.25, color=colors[method], label=method.upper())
        axis.set(xticks=range(5), xticklabels=list("ACDBE"), ylabel="Mean normalized success AUC", ylim=(0, 1), title="Learning-curve area")
        axis.legend(fontsize=8)
        fig.suptitle(f"{'SMOKE CHECK: ' if manifest['smoke'] else ''}{size}x{size}: mean and seed range; faint lines show individual seeds")
        fig.tight_layout()
        fig.savefig(target / f"learning_{size}.png", dpi=160)
        plt.close(fig)


def plot_diagnostics(target, manifest, rows, diagnostics):
    import matplotlib.pyplot as plt
    colors = {"dqn": "tab:blue", "icm": "tab:orange", "rnd": "tab:green"}
    conditions = "ACDBE"
    for size in manifest["sizes"]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for axis, metric, ylabel in zip(axes, ("late_training_triggers_per_100", "final_proximity"),
                ("Late training triggers per 100 steps", "Final evaluation distractor proximity")):
            for index, (method, color) in enumerate(colors.items()):
                for position, condition in enumerate(conditions):
                    values = [r[metric] for r in rows if r["phase"] in ("primary", "controls") and
                        (r["size"], r["method"], r["condition"]) == (size, method, condition) and r[metric] is not None]
                    x = position + (index - 1) * 0.25
                    axis.bar(x, np.mean(values) if values else np.nan, width=0.25, color=color,
                             label=method.upper() if position == 0 else None, alpha=0.7)
                    axis.scatter([x] * len(values), values, color="black", s=10)
            axis.set(xticks=range(5), xticklabels=list(conditions), ylabel=ylabel)
            axis.legend(fontsize=8)
            axis.grid(alpha=0.2)
        fig.suptitle(f"{size}x{size}: each point is one final-study training seed")
        fig.tight_layout()
        fig.savefig(target / f"behavior_{size}.png", dpi=160)
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for column, method in enumerate(("icm", "rnd")):
            for row, metric in enumerate(("mean_raw", "mean_scaled")):
                axis = axes[row, column]
                for index, (window, trigger) in enumerate((("early", 0), ("early", 1), ("late", 0), ("late", 1))):
                    values = []
                    for condition in conditions:
                        group = [r[metric] for r in diagnostics if r["phase"] in ("primary", "controls") and
                            (r["size"], r["method"], r["condition"], r["window"], r["trigger"]) ==
                            (size, method, condition, window, trigger) and r[metric] is not None]
                        values.append(np.mean(group) if group else np.nan)
                    axis.bar(np.arange(5) + (index - 1.5) * 0.2, values, width=0.2,
                             label=f"{window} {'trigger' if trigger else 'other'}")
                axis.set(title=method.upper(), xticks=range(5), xticklabels=list(conditions), ylabel=metric.replace("_", " "))
                axis.legend(fontsize=7)
                axis.grid(alpha=0.2)
        fig.suptitle(f"{size}x{size}: first/last 20%; mean across runs; no matching transitions = missing")
        fig.tight_layout()
        fig.savefig(target / f"intrinsic_{size}.png", dpi=160)
        plt.close(fig)
