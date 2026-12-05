# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Serve-command snippets shared by the CLI output, the TUI screens and the docs.

LM Studio's `lms` CLI is the single canonical example (`lms load` with the
sized context length); each format gets one native alternative on the next line.
"""

from __future__ import annotations


def serve_commands(repo: str, ctx: int, library: str) -> list[str]:
    """Return the commands that serve `repo` at the sized context length `ctx`."""
    lines = [f"lms load {repo} --context-length {ctx}", "lms chat"]
    if library == "mlx":
        lines.append(f"mlx_lm.generate --model {repo}   # native MLX alternative")
    else:
        lines.append(f"ollama: Modelfile 'PARAMETER num_ctx {ctx}'   # Ollama alternative")
    return lines


def serve_hint(repo: str, ctx: int, library: str) -> str:
    """One-line rendering of the serve commands, for status bars and footers."""
    return "  ·  ".join(serve_commands(repo, ctx, library))
