"""Map tool names to environment steps."""

from __future__ import annotations

from nimo.environment.grid_world import GridWorld, StepResult

TOOL_NAMES = frozenset(
    {"move_north", "move_south", "move_east", "move_west"},
)


def tool_name_to_direction(name: str) -> str:
    if name not in TOOL_NAMES:
        raise ValueError(f"unknown move tool: {name!r}")
    return name.removeprefix("move_")


def apply_tool(world: GridWorld, name: str) -> StepResult:
    direction = tool_name_to_direction(name)
    return world.step(direction)
