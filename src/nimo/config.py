"""Runtime configuration from environment (set `ANTHROPIC_API_KEY` in your shell or `.env`)."""

from __future__ import annotations

import os

DEFAULT_MODEL = "claude-sonnet-4-20250514"
DEFAULT_MEMORY_WINDOW = 30
DEFAULT_MAX_API_TURNS = 120
DEFAULT_MAX_TOKENS = 512


def anthropic_api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "Missing ANTHROPIC_API_KEY. Export it or add it to a `.env` file in the project root."
        )
    return key


def model_id() -> str:
    return os.environ.get("NIMO_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def memory_window_n() -> int:
    raw = os.environ.get("NIMO_MEMORY_N", str(DEFAULT_MEMORY_WINDOW))
    try:
        n = int(raw)
    except ValueError:
        return DEFAULT_MEMORY_WINDOW
    return max(1, n)


def max_api_turns() -> int:
    raw = os.environ.get("NIMO_MAX_API_TURNS", str(DEFAULT_MAX_API_TURNS))
    try:
        n = int(raw)
    except ValueError:
        return DEFAULT_MAX_API_TURNS
    return max(1, n)


def max_tokens() -> int:
    raw = os.environ.get("NIMO_MAX_TOKENS", str(DEFAULT_MAX_TOKENS))
    try:
        n = int(raw)
    except ValueError:
        return DEFAULT_MAX_TOKENS
    return max(256, n)
