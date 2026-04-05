"""Tests for tool name mapping and environment application."""

import pytest

from nimo.environment import GridWorld
from nimo.tools.executor import apply_tool, tool_name_to_direction


def test_tool_name_to_direction() -> None:
    assert tool_name_to_direction("move_north") == "north"


def test_unknown_tool_raises() -> None:
    with pytest.raises(ValueError, match="unknown"):
        tool_name_to_direction("move_up")


def test_apply_tool_moves_robot() -> None:
    w = GridWorld.from_layout(3, 3, set(), (0, 0), (2, 2))
    r = apply_tool(w, "move_south")
    assert r.moved_successfully is True
    assert "moved_south: success" in r.observations
