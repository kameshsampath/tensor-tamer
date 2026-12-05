# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""model-config: inspect a Hugging Face model's config.json for LLM/VLM sizing."""

from __future__ import annotations

import json
import os

import click

from .fit_models import GUIDE
from .hf import configure_cache, extract_sizing_specs, fetch_hf_config


@click.command(
    help="Inspect a Hugging Face model's config.json for LLM/VLM sizing.", epilog=f"Guide section 4.1: {GUIDE}"
)
@click.argument("model", required=False, metavar="MODEL")
@click.option("--ref", default="main", show_default=True, help="Branch, tag, or commit SHA")
@click.option("--token", default=None, help="HF token for gated or private models (or set HF_TOKEN)")
@click.option("--raw", is_flag=True, default=False, help="Print the raw config.json instead of the extracted specs")
@click.option(
    "--no-cache",
    is_flag=True,
    default=False,
    help="Ignore cached Hugging Face responses (1h TTL by default; override with TENSOR_TAMER_CACHE_TTL)",
)
@click.option(
    "--tui",
    is_flag=True,
    default=False,
    help="Interactive search UI (needs the 'tui' dependency group); MODEL is the initial search",
)
def main(model: str | None, ref: str, token: str | None, raw: bool, no_cache: bool, tui: bool):
    if no_cache:
        configure_cache(0)
    token = token or os.environ.get("HF_TOKEN")

    if tui:
        try:
            from .config_tui import run_config_tui
        except ImportError:
            raise click.ClickException(
                "the TUI needs the 'tui' dependency group: "
                "uv run --group tui model-config --tui  (or: uvx --with textual --from git+... model-config --tui)"
            ) from None
        run_config_tui(search=model or "", token=token, raw=raw)
        return
    if not model:
        raise click.UsageError("MODEL is required unless --tui is given.")
    try:
        cfg = fetch_hf_config(model, ref=ref, token=token)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    output = cfg if raw else extract_sizing_specs(cfg)
    click.echo(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
