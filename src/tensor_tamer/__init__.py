# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""tensor-tamer: memory sizing and model-fitting tools for self-hosted LLMs."""

import click


def _launch_menu() -> None:
    try:
        from .menu_tui import run_menu
    except ImportError:
        raise click.ClickException(
            "the TUI needs the 'tui' dependency group: "
            "uv run --group tui tensor-tamer tui  (or: uvx --with textual --from git+... tensor-tamer tui)"
        ) from None
    run_menu()


@click.group(invoke_without_command=True, help="Tensor Tamer: tame oversized LLMs to fit your hardware.")
@click.option("--tui", "launch_tui", is_flag=True, help="Launch the interactive menu (same as the 'tui' command)")
@click.pass_context
def main(ctx: click.Context, launch_tui: bool) -> None:
    """Entry point group; see fit-models / model-config for the tools."""
    if launch_tui and ctx.invoked_subcommand is None:
        _launch_menu()


@main.command(help="Launch the interactive menu (fit-models and model-config); needs the 'tui' group")
def tui() -> None:
    _launch_menu()


if __name__ == "__main__":
    main()
