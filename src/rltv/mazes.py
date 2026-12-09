"""Validated custom layouts and deterministic branching maze generation."""

from collections import deque
from pathlib import Path

import numpy as np


CLASSIC = (
    "#########", "#S......#", "#.#.###.#", "#T#...#.#", "###.#.#.#",
    "#...#...#", "#.#####.#", "#......G#", "#########",
)
MOVEMENTS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def distances(layout, start):
    height, width = len(layout), len(layout[0])
    found = {start: 0}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for dr, dc in MOVEMENTS:
            nxt = row + dr, col + dc
            if (0 <= nxt[0] < height and 0 <= nxt[1] < width
                    and layout[nxt[0]][nxt[1]] != "#" and nxt not in found):
                found[nxt] = found[row, col] + 1
                queue.append(nxt)
    return found


def validate_layout(layout):
    if not layout or any(not isinstance(row, str) for row in layout):
        raise ValueError("layout must be a nonempty sequence of strings")
    height, width = len(layout), len(layout[0])
    if height < 3 or width < 3 or any(len(row) != width for row in layout):
        raise ValueError("layout must be rectangular and at least 3 by 3")
    if set("".join(layout)) - set("#.SGT"):
        raise ValueError("layout symbols must be #, ., S, G, or T")
    if any("".join(layout).count(marker) != 1 for marker in "SGT"):
        raise ValueError("layout needs exactly one S, G, and T")
    if (set(layout[0] + layout[-1]) != {"#"}
            or any(row[0] != "#" or row[-1] != "#" for row in layout)):
        raise ValueError("layout must have a closed wall boundary")
    start = next((r, c) for r, row in enumerate(layout) for c, value in enumerate(row) if value == "S")
    reachable = distances(layout, start)
    if len(reachable) != sum(value != "#" for row in layout for value in row):
        raise ValueError("all non-wall cells, including G and T, must be reachable from S")
    return tuple(layout)


def branching_maze(height, width, seed, goal_distance=None):
    """Randomized DFS spanning maze with a reserved two-step TV side branch.

    Goal distance defaults to 2*(max(height,width)-1), capped by the available
    eccentricity. An explicitly requested distance must be attainable exactly.
    """
    if min(height, width) < 7 or height % 2 == 0 or width % 2 == 0:
        raise ValueError("branching maze dimensions must be odd and at least 7")
    grid = np.full((height, width), "#", dtype="<U1")
    rng = np.random.default_rng(seed)
    start, tv = (1, 1), (3, 1)
    seen = {start, tv}
    grid[start] = "."
    stack = [start]
    while stack:
        row, col = stack[-1]
        neighbors = [(row + 2 * dr, col + 2 * dc) for dr, dc in MOVEMENTS
                     if 0 < row + 2 * dr < height - 1 and 0 < col + 2 * dc < width - 1
                     and (row + 2 * dr, col + 2 * dc) not in seen]
        if not neighbors:
            stack.pop()
            continue
        nxt = neighbors[int(rng.integers(len(neighbors)))]
        seen.add(nxt)
        grid[(row + nxt[0]) // 2, (col + nxt[1]) // 2] = "."
        grid[nxt] = "."
        stack.append(nxt)
    grid[2, 1] = "."
    grid[tv] = "T"
    grid[start] = "S"
    paths = distances(grid, start)
    distance = min(2 * (max(height, width) - 1), max(paths.values())) if goal_distance is None else goal_distance
    candidates = [cell for cell, length in paths.items() if length == distance and cell not in (start, tv)]
    if not candidates:
        raise ValueError(f"Requested goal distance {distance} is unavailable; maximum is {max(paths.values())}")
    grid[candidates[int(rng.integers(len(candidates)))]] = "G"
    return validate_layout(tuple("".join(row) for row in grid))


def add_maze_arguments(parser):
    parser.add_argument("--maze", choices=("classic", "branching", "custom"))
    parser.add_argument("--size", type=int, help="Square branching maze size")
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--maze-seed", type=int)
    parser.add_argument("--goal-distance", type=int)
    parser.add_argument("--layout-file", type=Path, help="Text layout using # . S G T")


def apply_maze_arguments(args, environment):
    environment = dict(environment)
    if args.layout_file is not None:
        if any(value is not None for value in (args.size, args.height, args.width, args.goal_distance)):
            raise ValueError("layout-file cannot be combined with dimensions or goal-distance")
        if args.maze not in (None, "custom"):
            raise ValueError("layout-file requires a custom maze")
        environment.update(maze="custom", layout=args.layout_file.read_text(encoding="utf-8").splitlines(), goal_distance=None)
    elif any(value is not None for value in (args.size, args.height, args.width)):
        environment.update(maze=args.maze or "branching", layout=None)
    if args.maze is not None:
        environment["maze"] = args.maze
    if args.size is not None:
        if args.height is not None or args.width is not None:
            raise ValueError("size cannot be combined with height/width")
        environment.update(height=args.size, width=args.size)
    for argument, key in ((args.height, "height"), (args.width, "width"),
                          (args.maze_seed, "maze_seed"), (args.goal_distance, "goal_distance")):
        if argument is not None:
            environment[key] = argument
    return environment
