"""Scripted goal-reaching or repeated distractor interactions."""

import argparse

from rltv.env import Action, GridWorld, GridWorldConfig
from rltv.mazes import add_maze_arguments, apply_maze_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=list("ABCDE"), default="C")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--interactions", type=int, default=0)
    add_maze_arguments(parser)
    args = parser.parse_args()
    if not 0 <= args.interactions <= 180:
        parser.error("--interactions must be between 0 and 180")
    try:
        environment = apply_maze_arguments(args, {"condition": args.condition})
    except ValueError as error:
        parser.error(str(error))
    env = GridWorld(GridWorldConfig(**environment), render_mode="ansi")
    env.reset(seed=args.seed)
    required = (len(env.shortest_path(target=env.distractor)) + args.interactions
                + len(env.shortest_path(start=env.distractor)) if args.interactions else len(env.shortest_path()))
    if required > env.config.max_steps:
        parser.error(f"Scripted rollout needs {required} steps; choose a closer goal or fewer interactions")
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
