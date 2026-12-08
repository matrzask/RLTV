"""Train an extrinsic-only DQN and record reproducible baseline metrics."""

import argparse
import csv
import importlib.metadata
import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from rltv.dqn import DQNAgent, DQNConfig
from rltv.env import GridWorld, GridWorldConfig
from rltv.evaluate import evaluate


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 101
    total_steps: int = 25_000
    evaluation_interval: int = 5_000
    evaluation_episodes: int = 20
    final_evaluation_episodes: int = 50
    environment: GridWorldConfig = field(default_factory=GridWorldConfig)
    agent: DQNConfig = field(default_factory=DQNConfig)

    def __post_init__(self):
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if min(self.total_steps, self.evaluation_interval, self.evaluation_episodes,
               self.final_evaluation_episodes) <= 0:
            raise ValueError("Step and evaluation budgets must be positive")


def _git_metadata():
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                         text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def train(config: TrainingConfig, output):
    output = Path(output)
    # Refuse to overwrite any existing experiment directory.
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    env_seed, agent_seed, evaluation_seed = [int(s.generate_state(1)[0])
                                           for s in np.random.SeedSequence(config.seed).spawn(3)]
    metadata = {"method": "dqn", "config": asdict(config),
                "seeds": {"training": config.seed, "environment": env_seed,
                          "agent": agent_seed, "evaluation": evaluation_seed},
                "versions": {name: importlib.metadata.version(name)
                             for name in ("rltv", "numpy", "gymnasium", "torch")},
                "python": platform.python_version(), "platform": platform.platform(),
                "device": "cpu", "torch_threads": 1, "git": _git_metadata(),
                "checkpoint_purpose": "evaluation only; exact training resume is not supported",
                "metrics": {"near_distractor": "post-step Manhattan distance <= 1",
                            "triggers": "valid interactions, including the neutral A condition",
                            "evaluation": "greedy, frozen, in the training condition",
                            "steps_to_goal": "successful evaluation episodes only"}}
    (output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    env = GridWorld(config.environment)
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, config.agent, agent_seed)
    observation, _ = env.reset(seed=env_seed)
    episode_return = episode_near = episodes = training_successes = 0
    losses, evaluation_rows = [], []
    started = time.perf_counter()
    evaluation_steps = 0

    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as episode_file, \
            (output / "evaluations.csv").open("w", newline="", encoding="utf-8") as eval_file:
        episode_writer = csv.DictWriter(episode_file, fieldnames=[
            "step", "episode", "extrinsic_return", "steps", "success", "triggers",
            "near_distractor_fraction", "unique_cells", "epsilon"])
        episode_writer.writeheader()
        evaluation_writer = None

        def record_evaluation(step, count):
            nonlocal evaluation_writer, evaluation_steps
            result = evaluate(agent, config.environment, episodes=count, seed=evaluation_seed)
            evaluation_steps += int(round(result["mean_episode_steps"] * count))
            row = {"step": step, **result,
                   "mean_training_loss": float(np.mean(losses)) if losses else None,
                   "training_episodes": episodes, "training_successes": training_successes,
                   "elapsed_seconds": time.perf_counter() - started}
            losses.clear()
            if evaluation_writer is None:
                evaluation_writer = csv.DictWriter(eval_file, fieldnames=list(row))
                evaluation_writer.writeheader()
            evaluation_writer.writerow(row)
            eval_file.flush()
            evaluation_rows.append(row)
            print(f"step={step:>7} success={result['success_rate']:.0%} "
                  f"goal_steps={result['steps_to_goal']} "
                  f"training_successes={training_successes} "
                  f"seconds={row['elapsed_seconds']:.1f}", flush=True)

        record_evaluation(0, config.evaluation_episodes)
        for step in range(1, config.total_steps + 1):
            action = agent.act(observation, step=step - 1)
            next_observation, reward, terminated, truncated, info = env.step(action)
            # Store the actual final observation; reset only after insertion.
            agent.replay.add(observation, action, reward, next_observation, terminated)
            loss = agent.update(step)
            if loss is not None:
                losses.append(loss)
            episode_return += reward
            episode_near += int(info["near_distractor"])
            observation = next_observation
            if terminated or truncated:
                episodes += 1
                training_successes += int(terminated)
                episode_writer.writerow({"step": step, "episode": episodes,
                    "extrinsic_return": episode_return, "steps": info["steps"],
                    "success": int(terminated), "triggers": info["triggers"],
                    "near_distractor_fraction": episode_near / info["steps"],
                    "unique_cells": info["unique_cells"], "epsilon": agent.epsilon(step)})
                episode_file.flush()
                observation, _ = env.reset()
                episode_return = episode_near = 0
            if step % config.evaluation_interval == 0 or step == config.total_steps:
                count = (config.final_evaluation_episodes if step == config.total_steps
                         else config.evaluation_episodes)
                record_evaluation(step, count)

    checkpoint = {"online": agent.online.state_dict(), "agent_config": asdict(config.agent),
                  "environment_config": asdict(config.environment), "seed": agent_seed,
                  "observation_size": int(env.observation_space.shape[0]),
                  "actions": int(env.action_space.n), "training_step": config.total_steps,
                  "purpose": "evaluation_only"}
    torch.save(checkpoint, output / "policy.pt")
    area = sum((b["step"] - a["step"]) * (a["success_rate"] + b["success_rate"]) / 2
               for a, b in zip(evaluation_rows, evaluation_rows[1:])) / config.total_steps
    summary = {"status": "complete", "method": "dqn", "seed": config.seed,
               "condition": config.environment.condition, "training_steps": config.total_steps,
               "evaluation_steps": evaluation_steps, "normalized_success_auc": area,
               "final_evaluation": evaluation_rows[-1],
               "wall_seconds": time.perf_counter() - started}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    env.close()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON file matching TrainingConfig")
    parser.add_argument("--condition", choices=list("ABCDE"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    environment = data.pop("environment", {})
    agent = data.pop("agent", {})
    if args.condition is not None:
        environment["condition"] = args.condition
    if args.seed is not None:
        data["seed"] = args.seed
    if args.steps is not None:
        data["total_steps"] = args.steps
    config = TrainingConfig(**data, environment=GridWorldConfig(**environment), agent=DQNConfig(**agent))
    try:
        train(config, args.output)
    except Exception as error:
        if args.output.exists() and not (args.output / "summary.json").exists():
            # A pre-existing run must never be modified by a rejected overwrite.
            if not isinstance(error, FileExistsError):
                (args.output / "failure.json").write_text(
                    json.dumps({"status": "failed", "error": repr(error)}, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
