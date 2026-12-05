# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""In-app help screen: the sizing guide, inside the TUI.

Every screen binds `?` to this modal, so the math behind a verdict is one
keypress away instead of living only in docs/model-sizing-guide.md.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Footer, Header, Label, Markdown, Static

GUIDE_URL = "https://github.com/kameshsampath/tensor-tamer/blob/main/docs/model-sizing-guide.md"

GUIDE_MD = f"""
## The master equation

`RAM_needed = W_GB + KV_GB + R_GB` — weights, KV cache, runtime headroom.

- **Weights** — `P_B x (b_weight / 8) x m_quant`. A real file size beats that
  formula whenever the repo ships the quantization you asked for.
- **KV cache** — `2 x L x n_kv x d_head x C x B_kv x S / 1e9`
  (`B_kv` = 2 for FP16, 1 for FP8; `C` = context per slot, `S` = slots).
- **Runtime** — engine overhead, 1 GB by default.

## The budget rule

Budget 85% of the pool, never all of it: the OS, the engine and transient
buffers need room. On Apple Silicon the pool is unified memory; on a discrete-GPU
PC it is VRAM, not system RAM.

## Units

All numbers are **decimal GB** (1 GB = 1e9 bytes), matching Hugging Face file
sizes and what the OS reports for total memory. A 24 GiB machine therefore shows
a pool of about 25.8 GB — same memory, decimal units.

## Solving for context

`C_max = (budget - W_GB - R_GB) x 1e9 / (2 x L x n_kv x d_head x B_kv x S)`.
To make a model fit, shrink `C`, switch the KV cache to FP8, or serve fewer slots.

## Commands

- `lms load <repo> --context-length <C>` — serve at the sized context
- `lms chat` — talk to the loaded model
- `lms server start` — OpenAI-compatible endpoint on `localhost:1234`

Full guide, worked examples and glossary: {GUIDE_URL}
"""


class GuideScreen(ModalScreen):
    """Scrollable sizing-guide summary, dismissed with `?` or Esc."""

    CSS = """
    #guide-wrap { padding: 1 2; background: $surface; }
    #guide-title { text-style: bold; }
    #guide-foot { color: $text-muted; padding: 1 2 0 2; }
    """

    BINDINGS = [
        Binding("f1", "dismiss_guide", "Close", priority=True),
        Binding("escape", "dismiss_guide", "Close", priority=True),
        Binding("question_mark", "dismiss_guide", "Close", show=False, priority=True),
        Binding("q", "dismiss_guide", "Close", show=False),
    ]

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id="guide-wrap"):
            yield Label("Sizing guide — F1 or Esc closes this", id="guide-title")
            yield Markdown(GUIDE_MD)
        yield Static(f"Full math and worked examples: {GUIDE_URL}", id="guide-foot")
        yield Footer()

    def action_dismiss_guide(self) -> None:
        self.dismiss()
