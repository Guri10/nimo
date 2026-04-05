"""Tests for Layer 1 rolling memory."""

from nimo.memory.rolling import RollingMemory


def test_rolling_memory_drops_oldest() -> None:
    m = RollingMemory(window_size=3)
    for i in range(5):
        m.append_turn(f"move_east", [f"obs{i}"])
    assert len(m) == 3
    text = m.format_for_prompt()
    assert "obs0" not in text
    assert "obs1" not in text
    assert "obs4" in text


def test_format_includes_preamble() -> None:
    m = RollingMemory(10)
    m.append_turn("move_north", ["moved_north: blocked"], assistant_preamble="Checking north")
    out = m.format_for_prompt()
    assert "assistant_note: Checking north" in out
    assert "tool: move_north" in out
    assert "moved_north: blocked" in out


def test_empty_memory_format() -> None:
    m = RollingMemory(5)
    assert "no moves yet" in m.format_for_prompt()
