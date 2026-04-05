"""CLI: run one grid episode with Claude (requires `ANTHROPIC_API_KEY`)."""

from __future__ import annotations

import argparse

from dotenv import load_dotenv

from nimo import config
from nimo.agent.run_episode import run_episode
from nimo.environment.grid_world import GridWorld


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Run the Nimo grid-world agent (LangGraph + ChatAnthropic tool use).",
    )
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for environment reset")
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model id (default: env NIMO_MODEL or {config.DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--memory-n",
        type=int,
        default=None,
        help=f"Rolling memory window size (default: env NIMO_MEMORY_N or {config.DEFAULT_MEMORY_WINDOW})",
    )
    parser.add_argument(
        "--max-api-turns",
        type=int,
        default=None,
        help=f"Safety cap on assistant turns (default: env NIMO_MAX_API_TURNS or {config.DEFAULT_MAX_API_TURNS})",
    )
    parser.add_argument("--rows", type=int, default=10, help="Grid rows (default 10)")
    parser.add_argument("--cols", type=int, default=10, help="Grid columns (default 10)")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=100,
        help="Environment step budget per episode (default 100)",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Print only summary line")
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream assistant tokens and tool/env lines to stdout as they arrive (no batch reprint)",
    )
    args = parser.parse_args()

    _ = config.anthropic_api_key()

    world = GridWorld(rows=args.rows, cols=args.cols, max_steps=args.max_steps)

    use_stream = args.stream and not args.quiet

    result = run_episode(
        world,
        model=args.model,
        memory_n=args.memory_n,
        seed=args.seed,
        verbose=False,
        stream_stdout=use_stream,
        max_api_turns=args.max_api_turns,
    )

    if not args.quiet and not use_stream:
        for line in result.transcript:
            print(line)
    elif use_stream and not args.quiet:
        for line in result.transcript:
            if line.startswith("[stop]"):
                print(line, flush=True)
    print(f"success={result.success} env_steps={result.steps}")


if __name__ == "__main__":
    main()
