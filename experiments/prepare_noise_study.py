"""Prepare the proposed 66-run study without starting any training."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from rltv.env import GridWorld
from rltv.train import config_from_dict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/proposed_noise_study"))
    parser.add_argument("--epsilon-decay", type=int, default=60000,
                        help="Provisional shared schedule from the 11x11 calibration")
    args = parser.parse_args()
    if args.epsilon_decay <= 0:
        parser.error("epsilon-decay must be positive")
    root = Path(__file__).resolve().parents[1]
    configurations, runs, layouts = {}, [], {}
    for size in (11, 15):
        for method in ("dqn", "icm", "rnd"):
            data = json.loads((root / "configs" / f"{method}_pilot.json").read_text())
            data.update(seed=501, total_steps=100000, evaluation_interval=10000)
            data["agent"]["epsilon_decay_steps"] = args.epsilon_decay
            data["environment"].update(maze="branching", height=size, width=size,
                maze_seed=17, goal_distance=2 * (size - 1), condition="A")
            config = config_from_dict(data)
            env = GridWorld(config.environment)
            layouts[str(size)] = list(env.layout)
            env.close()
            name = f"{method}_{size}"
            configurations[name] = asdict(config)
            config_path = (args.output / f"{name}.json").resolve()
            for condition in "ACDBE":
                for seed in ((501, 502, 503) if condition in "ACD" else (501,)):
                    run_name = f"{name}_{condition}_seed{seed}"
                    runs.append({"name": run_name, "size": size, "method": method,
                        "condition": condition, "seed": seed, "training_steps": 100000,
                        "command": [sys.executable, "-m", "rltv.train", "--config", str(config_path),
                            "--condition", condition, "--seed", str(seed), "--output",
                            str((args.output / run_name).resolve())]})
    assert len(runs) == 66 and sum(run["training_steps"] for run in runs) == 6600000
    args.output.mkdir(parents=True, exist_ok=False)
    for name, config in configurations.items():
        (args.output / f"{name}.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    manifest = {"status": "proposed; readiness checks required; no runs launched",
        "working_directory": str(root), "layouts": layouts, "runs": runs,
        "training_steps": 6600000, "primary_runs": 54, "exploratory_runs": 12,
        "max_evaluation_steps_per_run": 50000}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(runs)} proposed runs in {args.output}; training has not started.")


if __name__ == "__main__":
    main()
