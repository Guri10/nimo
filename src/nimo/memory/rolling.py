"""Layer 1: rolling window of recent tool choices and observations."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryTurn:
    tool_name: str
    observation_lines: tuple[str, ...]
    assistant_preamble: str | None = None


class RollingMemory:
    """Keeps the last N environment turns (one entry per executed tool)."""

    def __init__(self, window_size: int) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self._window_size = window_size
        self._turns: deque[MemoryTurn] = deque(maxlen=window_size)

    def append_turn(
        self,
        tool_name: str,
        observation_lines: list[str],
        assistant_preamble: str | None = None,
    ) -> None:
        preamble = (assistant_preamble or "").strip() or None
        self._turns.append(
            MemoryTurn(
                tool_name=tool_name,
                observation_lines=tuple(observation_lines),
                assistant_preamble=preamble,
            )
        )

    def format_for_prompt(self) -> str:
        """Stable, scan-friendly block for injection into user messages."""
        if not self._turns:
            return "### Transcript (last N turns)\n(no moves yet)\n"
        lines: list[str] = ["### Transcript (last N turns)"]
        for i, turn in enumerate(self._turns, start=1):
            lines.append(f"--- Turn {i} ---")
            if turn.assistant_preamble:
                lines.append(f"assistant_note: {turn.assistant_preamble}")
            lines.append(f"tool: {turn.tool_name}")
            lines.append("observations:")
            for obs in turn.observation_lines:
                lines.append(f"  {obs}")
        lines.append("")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._turns)
