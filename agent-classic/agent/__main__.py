"""CLI entry: `python -m agent "<question>"`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import click


def _maybe_load_dotenv() -> None:
    """Lightweight .env loader to avoid pulling python-dotenv as a dep."""
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


@click.command()
@click.argument("question", nargs=-1, required=True)
@click.option("--steps/--no-steps", default=False, help="Print step trace summary.")
def main(question: tuple[str, ...], steps: bool) -> None:
    _maybe_load_dotenv()
    from agent.agent import run

    q = " ".join(question)
    result = run(q)

    print(result.final_text)

    if steps:
        print("\n---", file=sys.stderr)
        print(f"steps: {result.steps}", file=sys.stderr)
        for i, tc in enumerate(result.tool_calls):
            print(f"  {i+1}. {tc['name']}({list(tc['input'].keys())})", file=sys.stderr)


if __name__ == "__main__":
    main()
