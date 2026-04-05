"""Anthropic Messages API tool definitions for grid movement."""

from __future__ import annotations

_MOVE_DESC = "One step in this direction; observations are moved_*: success|blocked, destination_reached, or episode_ended:*."

_EMPTY_OBJECT_SCHEMA: dict = {"type": "object", "properties": {}}

TOOL_DEFINITIONS: list[dict] = [
    {
        "name": "move_north",
        "description": _MOVE_DESC + " North: row-1.",
        "input_schema": _EMPTY_OBJECT_SCHEMA,
    },
    {
        "name": "move_south",
        "description": _MOVE_DESC + " South: row+1.",
        "input_schema": _EMPTY_OBJECT_SCHEMA,
    },
    {
        "name": "move_east",
        "description": _MOVE_DESC + " East: col+1.",
        "input_schema": _EMPTY_OBJECT_SCHEMA,
    },
    {
        "name": "move_west",
        "description": _MOVE_DESC + " West: col-1.",
        "input_schema": _EMPTY_OBJECT_SCHEMA,
    },
]
