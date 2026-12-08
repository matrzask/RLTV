"""Frozen greedy evaluation of learned DQN, DQN + ICM, or DQN + RND policies."""

import argparse
import json
from dataclasses import asdict

import numpy as np
import torch

from rltv.dqn import DQNAgent, DQNConfig
from rltv.env import GridWorld, GridWorldConfig


def evaluate(agent, env_config, *, episodes=20, seed=10_000):
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    env = GridWorld(env_config)
    was_training = agent.online.training
    agent.online.eval()
    returns, lengths, successes, triggers, proximity, coverage = [], [], [], [], [], []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            total_reward = near = 0
            while True:
                action = agent.act(observation, greedy=True)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                near += int(info["near_distractor"])
                if terminated or truncated:
                    returns.append(total_reward)
                    lengths.append(info["steps"])
                    successes.append(info["success"])
                    triggers.append(info["triggers"])
                    proximity.append(near)
                    coverage.append(info["unique_cells"])
                    break
    finally:
        agent.online.train(was_training)
        env.close()
    successful_lengths = [length for length, success in zip(lengths, successes) if success]
    return {"episodes": episodes, "success_rate": float(np.mean(successes)),
            "extrinsic_return": float(np.mean(returns)),
            "mean_episode_steps": float(np.mean(lengths)),
            "steps_to_goal": float(np.mean(successful_lengths)) if successful_lengths else None,
            "triggers_per_100_steps": 100 * sum(triggers) / sum(lengths),
            "near_distractor_fraction": sum(proximity) / sum(lengths),
            "mean_unique_cells": float(np.mean(coverage))}


def load_policy(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "icm_config" in checkpoint:
        from rltv.icm import ICMDQNAgent, ICMConfig
        agent = ICMDQNAgent(checkpoint["observation_size"], checkpoint["actions"],
            DQNConfig(**checkpoint["agent_config"]), checkpoint["seed"], ICMConfig(**checkpoint["icm_config"]))
        agent.icm.load_state_dict(checkpoint["icm"])
        for key in ("count", "sum_squares"):
            setattr(agent.reward_scale, key, checkpoint["reward_scale"][key])
    elif "rnd_config" in checkpoint:
        from rltv.rnd import RNDDQNAgent, RNDConfig
        agent = RNDDQNAgent(checkpoint["observation_size"], checkpoint["actions"],
            DQNConfig(**checkpoint["agent_config"]), checkpoint["seed"], RNDConfig(**checkpoint["rnd_config"]))
        agent.rnd.load_state_dict(checkpoint["rnd"])
        for key in ("count", "sum_squares"):
            setattr(agent.reward_scale, key, checkpoint["reward_scale"][key])
    else:
        agent = DQNAgent(checkpoint["observation_size"], checkpoint["actions"],
                         DQNConfig(**checkpoint["agent_config"]), checkpoint["seed"])
    agent.online.load_state_dict(checkpoint["online"])
    return agent, GridWorldConfig(**checkpoint["environment_config"])


def trace_policy(agent, env_config, *, seed=90_000):
    """Print one greedy trajectory for diagnosing loops and collisions."""
    env = GridWorld(env_config, render_mode="ansi")
    observation, info = env.reset(seed=seed)
    print(env.render())
    while True:
        position = info["position"]
        action = agent.act(observation, greedy=True)
        observation, reward, terminated, truncated, info = env.step(action)
        print(f"step={info['steps']} position={position} action={action} "
              f"next={info['position']} reward={reward}")
        if terminated or truncated:
            break
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=90_000)
    parser.add_argument("--trace", action="store_true", help="Print one additional greedy rollout")
    args = parser.parse_args()
    torch.set_num_threads(1)
    agent, env_config = load_policy(args.checkpoint)
    result = evaluate(agent, env_config, episodes=args.episodes, seed=args.seed)
    print(json.dumps({"environment": asdict(env_config), **result}, indent=2))
    if args.trace:
        trace_policy(agent, env_config, seed=args.seed)


if __name__ == "__main__":
    main()
