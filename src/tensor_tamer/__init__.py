# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""tensor-tamer: memory sizing and model-fitting tools for self-hosted LLMs."""

import click


@click.group(help="tensor-tamer: tame oversized LLMs to fit your hardware.")
def main() -> None:
    """Entry point group; see fit-models / model-config for the tools."""


@main.command(help="Launch the interactive menu (fit-models + model-config). Needs the 'tui' group.")
def tui() -> None:
    try:
        from .menu_tui import run_menu
    except ImportError:
        raise click.ClickException(
            "the TUI needs the 'tui' dependency group: "
            "uv run --group tui tensor-tamer tui  (or: uvx --with textual --from git+... tensor-tamer tui)"
        ) from None
    run_menu()


if __name__ == "__main__":
    main()
