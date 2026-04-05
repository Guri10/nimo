"""10×10-style grid world with boundary walls, interior segments, and text observations."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
from typing import Iterable

_DIRECTIONS = ("north", "south", "east", "west")
_DELTA = {
    "north": (-1, 0),
    "south": (1, 0),
    "east": (0, 1),
    "west": (0, -1),
}


@dataclass(frozen=True)
class StepResult:
    """Outcome of a single `GridWorld.step` call."""

    observations: list[str]
    done: bool
    moved_successfully: bool


def _bfs_reachable(
    rows: int,
    cols: int,
    walls: set[tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
) -> bool:
    if start == goal:
        return True
    if start in walls or goal in walls:
        return False
    q = deque([start])
    seen = {start}
    while q:
        r, c = q.popleft()
        for name in _DIRECTIONS:
            dr, dc = _DELTA[name]
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                continue
            if (nr, nc) in walls:
                continue
            if (nr, nc) == goal:
                return True
            if (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc))
    return False


def _generate_interior_walls(rng: random.Random, rows: int, cols: int) -> set[tuple[int, int]]:
    """Place 2–3 axis-aligned segments in the interior (row/col not on the outer edge)."""
    walls: set[tuple[int, int]] = set()
    if rows < 3 or cols < 3:
        return walls

    n_seg = rng.randint(2, 3)
    for _ in range(n_seg):
        for _ in range(80):
            horizontal = rng.random() < 0.5
            if horizontal:
                max_len = min(5, cols - 2)
                if max_len < 3:
                    break
                length = rng.randint(3, max_len)
                high_c0 = cols - length - 1
                if high_c0 < 1:
                    continue
                r = rng.randint(1, rows - 2)
                c0 = rng.randint(1, high_c0)
                seg = {(r, c0 + i) for i in range(length)}
            else:
                max_len = min(5, rows - 2)
                if max_len < 3:
                    break
                length = rng.randint(3, max_len)
                high_r0 = rows - length - 1
                if high_r0 < 1:
                    continue
                c = rng.randint(1, cols - 2)
                r0 = rng.randint(1, high_r0)
                seg = {(r0 + i, c) for i in range(length)}
            walls |= seg
            break
    return walls


class GridWorld:
    """
    Grid simulation: the agent only sees observation strings from `reset` and `step`.

    Coordinates are (row, col) with north = row - 1. Out-of-bounds and cells in `_walls`
    block movement. Boundary blocking does not add cells to `_walls`.
    """

    def __init__(
        self,
        rows: int = 10,
        cols: int = 10,
        max_steps: int = 100,
        seed: int | None = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.max_steps = max_steps
        self._rng = random.Random(seed)
        self._custom_layout = False
        self._walls: set[tuple[int, int]] = set()
        self._robot: tuple[int, int] = (0, 0)
        self._goal: tuple[int, int] = (0, 0)
        self._initial_robot: tuple[int, int] = (0, 0)
        self._initial_goal: tuple[int, int] = (0, 0)
        self._step_count = 0
        self._done = False

    @classmethod
    def from_layout(
        cls,
        rows: int,
        cols: int,
        walls: Iterable[tuple[int, int]],
        robot: tuple[int, int],
        goal: tuple[int, int],
        max_steps: int = 100,
    ) -> GridWorld:
        """Build a world with a fixed layout (for tests and scripted demos)."""
        w = set(walls)
        if robot in w or goal in w:
            raise ValueError("robot and goal must not lie on a wall cell")
        if not _bfs_reachable(rows, cols, w, robot, goal):
            raise ValueError("no path from robot to goal")
        obj = cls.__new__(cls)
        obj.rows = rows
        obj.cols = cols
        obj.max_steps = max_steps
        obj._rng = random.Random()
        obj._custom_layout = True
        obj._walls = w
        obj._robot = robot
        obj._goal = goal
        obj._initial_robot = robot
        obj._initial_goal = goal
        obj._step_count = 0
        obj._done = False
        return obj

    def reset(self, seed: int | None = None) -> list[str]:
        """Start a new episode. Random layout unless this instance was built with `from_layout`."""
        if seed is not None:
            self._rng.seed(seed)

        self._step_count = 0
        self._done = False

        if self._custom_layout:
            self._robot = self._initial_robot
            self._goal = self._initial_goal
            return [
                "Episode started. You do not know your position or the destination."
            ]

        attempts = 300
        for _ in range(attempts):
            self._walls = _generate_interior_walls(self._rng, self.rows, self.cols)
            free = [
                (r, c)
                for r in range(self.rows)
                for c in range(self.cols)
                if (r, c) not in self._walls
            ]
            if len(free) < 2:
                continue
            self._rng.shuffle(free)
            a, b = free[0], free[1]
            if _bfs_reachable(self.rows, self.cols, self._walls, a, b):
                self._robot = a
                self._goal = b
                break
        else:
            raise RuntimeError("failed to sample a reachable start/goal; retry or adjust grid size")

        return [
            "Episode started. You do not know your position or the destination."
        ]

    def step(self, direction: str) -> StepResult:
        d = direction.lower().strip()
        if d not in _DELTA:
            raise ValueError(f"invalid direction {direction!r}; expected one of {_DIRECTIONS}")

        if self._done:
            return StepResult(
                observations=["episode_ended: already_done"],
                done=True,
                moved_successfully=False,
            )

        self._step_count += 1
        dr, dc = _DELTA[d]
        r, c = self._robot
        nr, nc = r + dr, c + dc

        observations: list[str] = []
        moved = False
        if nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols or (nr, nc) in self._walls:
            observations.append(f"moved_{d}: blocked")
        else:
            self._robot = (nr, nc)
            observations.append(f"moved_{d}: success")
            moved = True
            if self._robot == self._goal:
                observations.append("destination_reached")

        at_goal = self._robot == self._goal
        timed_out = self._step_count >= self.max_steps and not at_goal
        done = at_goal or self._step_count >= self.max_steps
        if timed_out:
            observations.append("episode_ended: max_steps")

        self._done = done
        return StepResult(observations=observations, done=done, moved_successfully=moved)


if __name__ == "__main__":
    g = GridWorld(seed=0)
    print(g.reset())
    for _ in range(3):
        r = g.step("east")
        print(r)
