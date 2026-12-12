"""Executable module entry point for `python3 -m rebreather_scrubber_pick`."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from .cli import main as cli_main


def run_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Delegate execution to the package CLI and return process exit code."""
    effective_argv = list(argv) if argv is not None else sys.argv[1:]
    if not effective_argv and os.environ.get("SCRUBBER_DEFAULT_CMD"):
        effective_argv = [os.environ["SCRUBBER_DEFAULT_CMD"]]
    try:
        return cli_main(effective_argv)
    except KeyboardInterrupt:
        return 130
    except ValueError as exc:
        sys.stderr.write(f"argument error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
