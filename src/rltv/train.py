"""Train DQN with optional ICM or RND, recording task and curiosity diagnostics."""

import argparse
import csv
from contextlib import ExitStack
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
from rltv.icm import ICMDQNAgent, ICMConfig
from rltv.rnd import RNDDQNAgent, RNDConfig
from rltv.mazes import add_maze_arguments, apply_maze_arguments


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 101
    total_steps: int = 25_000
    evaluation_interval: int = 5_000
    evaluation_episodes: int = 20
    final_evaluation_episodes: int = 50
    environment: GridWorldConfig = field(default_factory=GridWorldConfig)
    agent: DQNConfig = field(default_factory=DQNConfig)
    method: str = "dqn"
    icm: ICMConfig | None = None
    rnd: RNDConfig | None = None

    def __post_init__(self):
        if self.method not in ("dqn", "icm", "rnd"):
            raise ValueError("method must be dqn, icm, or rnd")
        if (self.method == "icm") != (self.icm is not None):
            raise ValueError("ICM settings are required exactly when method is icm")
        if (self.method == "rnd") != (self.rnd is not None):
            raise ValueError("RND settings are required exactly when method is rnd")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if min(self.total_steps, self.evaluation_interval, self.evaluation_episodes,
               self.final_evaluation_episodes) <= 0:
            raise ValueError("Step and evaluation budgets must be positive")


def config_from_dict(data):
    data = dict(data)
    environment = GridWorldConfig(**data.pop("environment", {}))
    agent = DQNConfig(**data.pop("agent", {}))
    icm = data.pop("icm", None)
    rnd = data.pop("rnd", None)
    return TrainingConfig(**data, environment=environment, agent=agent,
                          icm=ICMConfig(**icm) if icm is not None else None,
                          rnd=RNDConfig(**rnd) if rnd is not None else None)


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
    curiosity_config = config.icm or config.rnd
    output = Path(output)
    # Refuse to overwrite any existing experiment directory.
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    env_seed, agent_seed, evaluation_seed = [int(s.generate_state(1)[0])
                                           for s in np.random.SeedSequence(config.seed).spawn(3)]
    metadata = {"method": config.method, "config": asdict(config),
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
    if config.icm is not None:
        metadata["seeds"]["icm"] = int(np.random.SeedSequence(agent_seed).spawn(4)[3].generate_state(1)[0])
        metadata["curiosity"] = {
            "bonus": "0.5 * mean squared next-feature prediction error",
            "encoder_gradient": "inverse loss only; both forward feature inputs and targets detached",
            "auxiliary_loss": "(1-forward_weight)*cross_entropy + forward_weight*mean_bonus",
            "updates": "same replay minibatch and schedule as DQN, separate optimizer",
            "normalization": "cumulative uncentered RMS including current raw reward; no mean subtraction",
            "replay": "collection-time scaled reward; stale bonuses are not recomputed",
            "evaluation": "no curiosity calculations, model updates, or scale updates"}
    if config.rnd is not None:
        metadata["seeds"]["rnd"] = int(np.random.SeedSequence(agent_seed).spawn(4)[3].generate_state(1)[0])
        metadata["curiosity"] = {
            "bonus": "mean squared predictor minus frozen target output on next observation",
            "target": "independent random initialization; gradients disabled; excluded from optimizer; eval mode",
            "updates": "predictor only; same replay minibatch and schedule as DQN",
            "normalization": "cumulative uncentered RMS including current raw reward; no mean subtraction",
            "replay": "collection-time scaled reward; stale bonuses are not recomputed",
            "evaluation": "no curiosity calculations, model updates, or scale updates"}
    env = GridWorld(config.environment)
    metadata["environment_details"] = {"layout": list(env.layout), "height": env.height, "width": env.width,
        "observation_size": int(env.observation_space.shape[0]), "shortest_goal_path": len(env.shortest_path()),
        "shortest_tv_path": len(env.shortest_path(target=env.distractor)), "reachable_cells": int((~env.walls).sum())}
    (output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    agent_class = {"dqn": DQNAgent, "icm": ICMDQNAgent, "rnd": RNDDQNAgent}[config.method]
    extras = {f"{config.method}_config": curiosity_config} if curiosity_config is not None else {}
    agent = agent_class(env.observation_space.shape[0], int(env.action_space.n), config.agent, agent_seed, **extras)
    observation, _ = env.reset(seed=env_seed)
    episode_return = episode_near = episodes = training_successes = 0
    losses, evaluation_rows = [], []
    started = time.perf_counter()
    evaluation_steps = 0
    training_seconds = evaluation_seconds = 0.0

    with ExitStack() as stack:
        def csv_handle(name):
            return stack.enter_context((output / name).open("w", newline="", encoding="utf-8"))
        episode_file, eval_file = csv_handle("episodes.csv"), csv_handle("evaluations.csv")
        intrinsic_writer = auxiliary_writer = None
        if curiosity_config is not None:
            intrinsic_writer = csv.DictWriter(csv_handle("intrinsic.csv"), fieldnames=[
                "step", "episode", "action", "valid_trigger", "raw", "scaled", "scale",
                "clipped", "weighted", "extrinsic", "training_reward", "terminated", "truncated"])
            intrinsic_writer.writeheader()
            metrics = (["icm_forward_loss", "icm_inverse_loss", "icm_inverse_accuracy", "icm_feature_variance"]
                       if config.method == "icm" else ["rnd_loss", "rnd_target_variance", "rnd_prediction_variance"])
            auxiliary_writer = csv.DictWriter(csv_handle("auxiliary.csv"), fieldnames=["step", *metrics])
            auxiliary_writer.writeheader()
        episode_writer = csv.DictWriter(episode_file, fieldnames=[
            "step", "episode", "extrinsic_return", "steps", "success", "triggers",
            "near_distractor_fraction", "unique_cells", "epsilon"])
        episode_writer.writeheader()
        evaluation_writer = None

        def record_evaluation(step, count):
            nonlocal evaluation_writer, evaluation_steps, evaluation_seconds
            evaluation_started = time.perf_counter()
            result = evaluate(agent, config.environment, episodes=count, seed=evaluation_seed)
            evaluation_seconds += time.perf_counter() - evaluation_started
            evaluation_steps += int(round(result["mean_episode_steps"] * count))
            row = {"step": step, **result,
                   "mean_training_loss": float(np.mean(losses)) if losses else None,
                   "training_episodes": episodes, "training_successes": training_successes,
                   "training_seconds": training_seconds, "evaluation_seconds": evaluation_seconds,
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
            step_started = time.perf_counter()
            action = agent.act(observation, step=step - 1)
            next_observation, reward, terminated, truncated, info = env.step(action)
            bonus = (agent.collection_bonus(observation, action, next_observation)
                     if curiosity_config is not None else {"raw": 0.0, "scaled": 0.0, "weighted": 0.0})
            training_reward = reward + bonus["weighted"]
            # Store the actual final observation; reset only after insertion.
            agent.replay.add(observation, action, training_reward, next_observation, terminated,
                             extrinsic_reward=reward, raw_intrinsic_reward=bonus["raw"],
                             scaled_intrinsic_reward=bonus["scaled"])
            if intrinsic_writer is not None:
                intrinsic_writer.writerow({"step": step, "episode": episodes + 1, "action": action,
                    "valid_trigger": int(info["valid_trigger"]), **bonus, "clipped": int(bonus["clipped"]),
                    "extrinsic": reward, "training_reward": training_reward,
                    "terminated": int(terminated), "truncated": int(truncated)})
            loss = agent.update(step)
            if auxiliary_writer is not None and agent.last_auxiliary_metrics is not None:
                auxiliary_writer.writerow({"step": step, **agent.last_auxiliary_metrics})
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
            training_seconds += time.perf_counter() - step_started
            if step % config.evaluation_interval == 0 or step == config.total_steps:
                count = (config.final_evaluation_episodes if step == config.total_steps
                         else config.evaluation_episodes)
                record_evaluation(step, count)

    checkpoint = {"online": agent.online.state_dict(), "agent_config": asdict(config.agent),
                  "environment_config": asdict(config.environment), "seed": agent_seed,
                  "observation_size": int(env.observation_space.shape[0]),
                  "actions": int(env.action_space.n), "training_step": config.total_steps,
                  "purpose": "evaluation_only"}
    if curiosity_config is not None:
        checkpoint[f"{config.method}_config"] = asdict(curiosity_config)
        checkpoint[config.method] = getattr(agent, config.method).state_dict()
        checkpoint["reward_scale"] = vars(agent.reward_scale)
    torch.save(checkpoint, output / "policy.pt")
    area = sum((b["step"] - a["step"]) * (a["success_rate"] + b["success_rate"]) / 2
               for a, b in zip(evaluation_rows, evaluation_rows[1:])) / config.total_steps
    summary = {"status": "complete", "method": config.method, "seed": config.seed,
               "condition": config.environment.condition, "training_steps": config.total_steps,
               "evaluation_steps": evaluation_steps, "normalized_success_auc": area,
               "final_evaluation": evaluation_rows[-1],
               "wall_seconds": time.perf_counter() - started}
    summary.update(training_seconds=training_seconds, evaluation_seconds=evaluation_seconds,
                   training_steps_per_second=config.total_steps / training_seconds)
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
    add_maze_arguments(parser)
    args = parser.parse_args()
    data = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    environment = data.pop("environment", {})
    try:
        environment = apply_maze_arguments(args, environment)
    except ValueError as error:
        parser.error(str(error))
    agent = data.pop("agent", {})
    if args.condition is not None:
        environment["condition"] = args.condition
    if args.seed is not None:
        data["seed"] = args.seed
    if args.steps is not None:
        data["total_steps"] = args.steps
    config = config_from_dict({**data, "environment": environment, "agent": agent})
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
