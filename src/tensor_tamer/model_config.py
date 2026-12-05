# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""model-config: inspect a Hugging Face model's config.json for LLM/VLM sizing."""
from __future__ import annotations

import json

import click

from .hf import extract_sizing_specs, fetch_hf_config


@click.command(help="Inspect Hugging Face model config.json for LLM/VLM sizing (guide section 4.1).")
@click.argument("model", metavar="MODEL")
@click.option("--ref", default="main", show_default=True, help="Branch, tag, or commit SHA.")
@click.option("--token", default=None, help="HF token for gated/private models (or set HF_TOKEN).")
@click.option("--raw", is_flag=True, default=False, help="Print full raw config.json instead of extracted specs.")
def main(model: str, ref: str, token: str | None, raw: bool):
    import os
    token = token or os.environ.get("HF_TOKEN")
    try:
        cfg = fetch_hf_config(model, ref=ref, token=token)
    except RuntimeError as exc:
        raise click.ClickException(str(exc))
    output = cfg if raw else extract_sizing_specs(cfg)
    click.echo(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
