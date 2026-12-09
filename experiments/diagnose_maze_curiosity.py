"""Summarize logged ICM learning and frozen policy loops without training."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from rltv.compare import read_csv
from rltv.env import GridWorld
from rltv.evaluate import load_policy


def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1] / "results/icm_maze_pilot"
    records = []
    for size in (11, 15):
        for seed in (401, 402):
            run = root / f"branching_{size}_seed{seed}"
            intrinsic = read_csv(run / "intrinsic.csv")
            auxiliary = read_csv(run / "auxiliary.csv")
            episodes = read_csv(run / "episodes.csv")
            record = {"size": size, "seed": seed, "windows": {}}
            for name, lower, upper in (("early", 0, 5000), ("late", 20000, 25000)):
                bonuses = [r for r in intrinsic if lower < int(r["step"]) <= upper]
                losses = [r for r in auxiliary if lower < int(r["step"]) <= upper]
                completed = [r for r in episodes if lower < int(r["step"]) <= upper]
                record["windows"][name] = {
                    **{field: float(np.mean([float(r[field]) for r in bonuses]))
                       for field in ("raw", "scaled", "weighted")},
                    **{field: float(np.mean([float(r[field]) for r in losses]))
                       for field in ("icm_forward_loss", "icm_inverse_accuracy", "icm_feature_variance")},
                    "episode_unique_cells": float(np.mean([float(r["unique_cells"]) for r in completed]))}
            agent, config = load_policy(run / "policy.pt")
            env = GridWorld(config)
            observation, info = env.reset(seed=90000)
            transitions = Counter()
            unchanged = 0
            while True:
                previous = info["position"]
                action = agent.act(observation, greedy=True)
                observation, _, terminated, truncated, info = env.step(action)
                unchanged += int(previous == info["position"])
                transitions[str((previous, action, info["position"]))] += 1
                if terminated or truncated:
                    break
            record["greedy_rollout"] = {"unchanged_position_fraction": unchanged / info["steps"],
                "unique_cells": info["unique_cells"], "common_transitions": transitions.most_common(3)}
            env.close()
            records.append(record)
            del agent
    (root / "diagnostics.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
