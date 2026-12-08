"""Scripted goal-reaching or repeated distractor interactions."""

import argparse

from rltv.env import Action, GridWorld, GridWorldConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=list("ABCDE"), default="C")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--interactions", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.interactions <= 180:
        parser.error("--interactions must be between 0 and 180")
    env = GridWorld(GridWorldConfig(condition=args.condition), render_mode="ansi")
    env.reset(seed=args.seed)
    print(env.render())
    if args.interactions:
        for action in env.shortest_path(target=env.distractor):
            env.step(action)
        for _ in range(args.interactions):
            _, _, _, _, info = env.step(Action.INTERACT)
            print(f"\nstep={info['steps']} triggers={info['triggers']}")
            print(env.render())
    for action in env.shortest_path(start=env.position):
        _, reward, terminated, truncated, info = env.step(action)
    print(f"\nGoal reached: {info['success']}; steps: {info['steps']}; reward: {reward}")
    env.close()


if __name__ == "__main__":
    main()
