"""Public entry point for running one grid episode (LangGraph + ChatAnthropic)."""

from __future__ import annotations

from dataclasses import dataclass

from dotenv import load_dotenv

from nimo import config
from nimo.agent.graph import run_episode_graph
from nimo.environment.grid_world import GridWorld
from nimo.memory.rolling import RollingMemory


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    steps: int
    transcript: list[str]


def run_episode(
    world: GridWorld,
    *,
    model: str | None = None,
    memory_n: int | None = None,
    seed: int | None = None,
    verbose: bool = False,
    stream_stdout: bool = False,
    max_api_turns: int | None = None,
    max_tokens: int | None = None,
) -> EpisodeResult:
    """
    Reset the world, then run the LangGraph agent until done or limits hit.

    Loads `.env` from the cwd if `python-dotenv` finds one (safe to call repeatedly).
    Requires `ANTHROPIC_API_KEY` for `ChatAnthropic` (same as Anthropic SDK).
    """
    load_dotenv()

    model_id = model or config.model_id()
    window = memory_n if memory_n is not None else config.memory_window_n()
    cap = max_api_turns if max_api_turns is not None else config.max_api_turns()
    tokens = max_tokens if max_tokens is not None else config.max_tokens()

    _ = config.anthropic_api_key()

    initial = world.reset(seed=seed)
    memory = RollingMemory(window_size=window)
    transcript: list[str] = ["[episode] reset: " + " | ".join(initial)]

    success, steps = run_episode_graph(
        world=world,
        memory=memory,
        initial_observation_lines=initial,
        transcript=transcript,
        model=model_id,
        max_tokens=tokens,
        max_api_turns=cap,
        stream_stdout=stream_stdout,
    )

    if verbose:
        for line in transcript:
            print(line)

    return EpisodeResult(success=success, steps=steps, transcript=transcript)
