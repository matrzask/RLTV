"""Gymnasium environment with matched action-triggered visual distractions."""

from collections import deque
from dataclasses import dataclass
from enum import IntEnum

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    INTERACT = 4


MAZE = (
    "#########",
    "#S......#",
    "#.#.###.#",
    "#T#...#.#",
    "###.#.#.#",
    "#...#...#",
    "#.#####.#",
    "#......G#",
    "#########",
)
MOVES = {Action.UP: (-1, 0), Action.DOWN: (1, 0),
         Action.LEFT: (0, -1), Action.RIGHT: (0, 1)}


@dataclass(frozen=True)
class GridWorldConfig:
    condition: str = "A"
    max_steps: int = 200
    pattern_seed: int = 1729

    def __post_init__(self):
        if self.condition not in "ABCDE" or len(self.condition) != 1:
            raise ValueError("condition must be A, B, C, D, or E")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")


class GridWorld(gym.Env):
    """Four flattened 9x9 grid planes followed by an 8x8 noise patch.

    A: neutral; B: persistent random; C: deterministic cycle;
    D: independently sampled balanced patterns; E: random cycle-library draws.
    Interact is valid only on T and costs one ordinary environment step.
    """

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 6}

    def __init__(self, config: GridWorldConfig | None = None, render_mode=None):
        super().__init__()
        self.config = config or GridWorldConfig()
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"Unsupported render mode: {render_mode}")
        self.render_mode = render_mode
        grid = np.array([list(row) for row in MAZE])
        self.walls = grid == "#"
        self.start = tuple(map(int, np.argwhere(grid == "S")[0]))
        self.goal = tuple(map(int, np.argwhere(grid == "G")[0]))
        self.distractor = tuple(map(int, np.argwhere(grid == "T")[0]))
        self.action_space = gym.spaces.Discrete(len(Action))
        self.observation_space = gym.spaces.Box(0, 1, shape=(388,), dtype=np.float32)
        library_rng = np.random.default_rng(self.config.pattern_seed)
        patterns = []
        while len(patterns) < 8:
            pattern = self._sample_pattern(library_rng)
            if not any(np.array_equal(pattern, old) for old in patterns):
                patterns.append(pattern)
        self.patterns = np.stack(patterns)
        self.patterns.flags.writeable = False
        self.position = self.start
        self.patch = np.zeros((8, 8), dtype=np.float32)
        self.phase = 0
        self.steps = 0
        self.triggers = 0
        self.visited = {self.start}
        self._done = True

    @staticmethod
    def _sample_pattern(rng) -> NDArray[np.float32]:
        pattern = np.zeros(64, dtype=np.float32)
        pattern[rng.choice(64, size=32, replace=False)] = 1
        return pattern.reshape(8, 8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.position = self.start
        self.steps = self.triggers = 0
        self.visited = {self.start}
        self._done = False
        self.phase = int(self.np_random.integers(len(self.patterns)))
        if self.config.condition in "CDE":
            self.patch = self.patterns[self.phase].copy()
        elif self.config.condition == "B":
            self.patch = self._sample_pattern(self.np_random)
        else:
            self.patch = np.zeros((8, 8), dtype=np.float32)
        return self._observation(), self._info(False)

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset before stepping a finished episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        action = Action(action)
        trigger = action == Action.INTERACT and self.position == self.distractor
        if action in MOVES:
            dr, dc = MOVES[action]
            destination = (self.position[0] + dr, self.position[1] + dc)
            if not self.walls[destination]:
                self.position = destination
        self.steps += 1
        self.triggers += int(trigger)
        self.visited.add(self.position)
        condition = self.config.condition
        if condition == "B" or (trigger and condition == "D"):
            self.patch = self._sample_pattern(self.np_random)
        elif trigger and condition in "CE":
            self.phase = ((self.phase + 1) % len(self.patterns) if condition == "C"
                          else int(self.np_random.integers(len(self.patterns))))
            self.patch = self.patterns[self.phase].copy()
        terminated = self.position == self.goal
        truncated = self.steps >= self.config.max_steps and not terminated
        self._done = terminated or truncated
        return self._observation(), float(terminated), terminated, truncated, self._info(trigger)

    def _observation(self):
        planes = np.zeros((4, 9, 9), dtype=np.float32)
        planes[0] = self.walls
        planes[(1, *self.position)] = 1
        planes[(2, *self.goal)] = 1
        planes[(3, *self.distractor)] = 1
        return np.concatenate((planes.ravel(), self.patch.ravel()))

    def _info(self, trigger):
        distance = sum(abs(a - b) for a, b in zip(self.position, self.distractor))
        return {"position": self.position, "valid_trigger": bool(trigger),
                "triggers": self.triggers, "near_distractor": distance <= 1,
                "unique_cells": len(self.visited), "steps": self.steps,
                "success": self.position == self.goal}

    def shortest_path(self, start=None, target=None):
        """Return movement actions from start to target using breadth-first search."""
        start = self.start if start is None else start
        target = self.goal if target is None else target
        queue = deque([(start, [])])
        seen = {start}
        while queue:
            position, actions = queue.popleft()
            if position == target:
                return actions
            for action, (dr, dc) in MOVES.items():
                nxt = (position[0] + dr, position[1] + dc)
                if (0 <= nxt[0] < 9 and 0 <= nxt[1] < 9
                        and not self.walls[nxt] and nxt not in seen):
                    seen.add(nxt)
                    queue.append((nxt, actions + [action]))
        raise ValueError("No feasible path")

    def render(self):
        if self.render_mode == "ansi":
            grid = [list(row) for row in MAZE]
            grid[self.start[0]][self.start[1]] = "."
            grid[self.position[0]][self.position[1]] = "@"
            patch_rows = ["".join("1" if x else "." for x in row) for row in self.patch]
            return "\n".join("".join(row) + "   " + (patch_rows[i] if i < 8 else "")
                             for i, row in enumerate(grid))
        if self.render_mode == "rgb_array":
            image = np.full((9, 18, 3), 235, dtype=np.uint8)
            image[:, :9][self.walls] = (35, 40, 45)
            image[self.goal] = (45, 180, 90)
            image[self.distractor] = (180, 80, 210)
            image[self.position] = (40, 120, 240)
            image[:8, 10:18] = (self.patch[:, :, None] * 255).astype(np.uint8)
            return np.repeat(np.repeat(image, 24, axis=0), 24, axis=1)
        return None
