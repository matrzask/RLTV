"""Equal-exposure ICM and direct pixel-prediction probes at the distractor."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rltv.compare import read_csv, write_csv
from rltv.env import Action, GridWorld, GridWorldConfig
from rltv.icm import ICM, ICMConfig


def dataset(condition, count, seed):
    """Intervene on current visible phase to match input support across C/D/E.

    Every pair is a valid one-step interaction at the TV, with the same current
    pattern inputs. Independent next draws prevent hidden phase/history effects.
    """
    env = GridWorld(GridWorldConfig(condition=condition))
    observation, _ = env.reset(seed=seed)
    for action in env.shortest_path(target=env.distractor):
        observation, *_ = env.step(action)
    rng = np.random.default_rng(seed)
    observations = np.repeat(observation[None], count, axis=0)
    next_observations = observations.copy()
    phases = np.arange(count) % 8
    for i, phase in enumerate(phases):
        observations[i, -64:] = env.patterns[phase].ravel()
        if condition == "C":
            patch = env.patterns[(phase + 1) % 8]
        elif condition == "D":
            patch = env._sample_pattern(rng)
        else:
            patch = env.patterns[int(rng.integers(8))]
        next_observations[i, -64:] = patch.ravel()
    env.close()
    return (torch.from_numpy(observations), torch.full((count,), int(Action.INTERACT)),
            torch.from_numpy(next_observations))


def run_probe(output, updates=1000, seeds=(301, 302, 303)):
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = ICMConfig()
    (output / "config.json").write_text(json.dumps({"icm": asdict(config), "updates": updates,
        "seeds": list(seeds), "conditions": list("CDE"), "training_transitions": 1024,
        "evaluation_transitions": 256, "batch_size": 64,
        "protocol": "Matched current library inputs, scripted valid interaction, fresh held-out next draws",
        "limitation": "Constant interaction action makes inverse learning trivial; feature collapse/suppression is possible"}, indent=2))
    rows = []
    for condition in "CDE":
        for seed in seeds:
            training = dataset(condition, 1024, seed)
            validation = dataset(condition, 256, seed + 100_000)
            icm = ICM(388, 5, config, seed)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 1)
                pixel = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.Sigmoid())
            optimizer = torch.optim.Adam(pixel.parameters(), lr=0.001)
            rng = np.random.default_rng(seed + 2)
            for step in range(updates + 1):
                if step % 100 == 0 or step == updates:
                    with torch.no_grad():
                        errors, logits, features, next_features = icm.quantities(*validation)
                        rows.append({"condition": condition, "seed": seed, "updates": step,
                            "icm_raw_bonus": float(errors.mean()),
                            "pixel_mse": float((pixel(validation[0][:, -64:]) - validation[2][:, -64:]).square().mean()),
                            "feature_variance": float(torch.cat((features, next_features)).var(dim=0, unbiased=False).mean()),
                            "inverse_accuracy": float((logits.argmax(dim=-1) == validation[1]).float().mean())})
                if step == updates:
                    break
                indices = rng.choice(1024, 64, replace=False)
                batch = tuple(tensor[indices] for tensor in training)
                icm.update(*batch)
                loss = (pixel(batch[0][:, -64:]) - batch[2][:, -64:]).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            print(f"Probe {condition} seed {seed}: pixel MSE={rows[-1]['pixel_mse']:.4f}, "
                  f"ICM bonus={rows[-1]['icm_raw_bonus']:.6f}", flush=True)
    write_csv(output / "curves.csv", rows)
    write_csv(output / "final.csv", [row for row in rows if row["updates"] == updates])
    plot_probe(output)


def plot_probe(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = read_csv(output / "curves.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for condition, color in zip("CDE", ("tab:green", "tab:red", "tab:purple")):
        for axis, metric, ylabel in zip(axes, ("pixel_mse", "icm_raw_bonus", "feature_variance"),
                                       ("Held-out next-patch MSE", "Held-out raw ICM bonus", "Feature variance")):
            for index, seed in enumerate(sorted({row["seed"] for row in rows})):
                group = [row for row in rows if row["condition"] == condition and row["seed"] == seed]
                axis.plot([int(row["updates"]) for row in group], [float(row[metric]) for row in group],
                          color=color, alpha=0.6, label=condition if index == 0 else None)
            axis.set(xlabel="Auxiliary updates (64 transitions per batch)", ylabel=ylabel)
            axis.grid(alpha=0.2)
            axis.legend(title="Condition")
    fig.suptitle("Equal-exposure scripted interactions; three seeds per condition")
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
    run_probe(args.output, updates=args.updates)


if __name__ == "__main__":
    main()
