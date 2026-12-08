"""Probe RND familiarity and the effect of ordering a fixed pattern library."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from rltv.compare import read_csv, write_csv
from rltv.env import GridWorld
from rltv.probe_icm import dataset
from rltv.rnd import RND, RNDConfig


def random_observations(template, count, rng):
    observations = template.repeat(count, 1)
    for i in range(count):
        observations[i, -64:] = torch.from_numpy(GridWorld._sample_pattern(rng).ravel())
    return observations


def run_probe(output, updates=1000, seeds=(301, 302, 303)):
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = RNDConfig()
    (output / "config.json").write_text(json.dumps({"rnd": asdict(config), "updates": updates,
        "seeds": list(seeds), "batch_size": 64, "evaluation_observations": 256,
        "protocol": "C/E have the identical 64-observation multiset per update, ordered versus shuffled; D uses fresh random patches",
        "interpretation": "RND target mapping is deterministic; random inputs do not imply irreducible distillation error"}, indent=2))
    rows = []
    for condition in "CDE":
        for seed in seeds:
            library = dataset("C", 8, seed)[0]
            rng = np.random.default_rng(seed + 1)
            evaluation = (random_observations(library[:1], 256, np.random.default_rng(seed + 100_000))
                          if condition == "D" else library.repeat(32, 1))
            model = RND(388, config, seed)
            target_before = {name: tensor.clone() for name, tensor in model.target.state_dict().items()}
            for step in range(updates + 1):
                if step % 100 == 0 or step == updates:
                    with torch.no_grad():
                        errors, targets, _ = model.quantities(evaluation)
                    rows.append({"condition": condition, "seed": seed, "updates": step,
                                 "raw_bonus": float(errors.mean()),
                                 "target_variance": float(targets.var(dim=0, unbiased=False).mean())})
                if step == updates:
                    break
                if condition == "D":
                    observations = random_observations(library[:1], 64, rng)
                else:
                    observations = library.repeat(8, 1)
                    if condition == "E":
                        observations = observations[rng.permutation(64)]
                model.update(observations)
            for name, tensor in model.target.state_dict().items():
                torch.testing.assert_close(tensor, target_before[name], rtol=0, atol=0)
            print(f"RND probe {condition} seed {seed}: held-out bonus={rows[-1]['raw_bonus']:.8f}", flush=True)
    write_csv(output / "curves.csv", rows)
    write_csv(output / "final.csv", [row for row in rows if row["updates"] == updates])
    plot_probe(output)


def plot_probe(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = read_csv(output / "curves.csv")
    fig, axis = plt.subplots(figsize=(8, 4))
    for condition, color in zip("CDE", ("tab:green", "tab:red", "tab:purple")):
        for index, seed in enumerate(sorted({row["seed"] for row in rows})):
            group = [row for row in rows if row["condition"] == condition and row["seed"] == seed]
            axis.plot([int(r["updates"]) for r in group], [max(float(r["raw_bonus"]), 1e-18) for r in group],
                      color=color, alpha=0.65, linestyle="--" if condition == "E" else "-",
                      label=condition if index == 0 else None)
    axis.set(xlabel="Predictor updates (64 observations per batch)", ylabel="Held-out raw RND bonus (log; floor 1e-18)",
             title="RND familiarity: identical C/E exposure, fresh random D observations", yscale="log")
    axis.legend(title="Condition")
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "probe.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=1000)
    args = parser.parse_args()
    if args.updates <= 0:
        parser.error("--updates must be positive")
    run_probe(args.output, args.updates)


if __name__ == "__main__":
    main()
