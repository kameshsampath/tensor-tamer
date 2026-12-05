# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Unified menu TUI: launch fit-models or model-config from one app.

Requires the 'tui' dependency group (textual). Run via `tensor-tamer tui`.
"""

from __future__ import annotations

from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import Button, Footer, Header, Label

from .config_tui import ModelConfigScreen
from .fit_models import DEFAULT_LIBRARY, detect_memory_gb
from .tui import FitModelsScreen


class MenuApp(App):
    """Pick a tool; each opens as a screen with a Back button to the menu."""

    TITLE = "Tensor Tamer"

    CSS = """
    #menu { height: auto; padding: 1 2; }
    #menu Button { width: 60; margin: 1 0; }
    """

    def __init__(self):
        super().__init__()
        try:
            self.ram, self.source = detect_memory_gb()
        except RuntimeError:
            self.ram, self.source = 16.0, "default (detection failed; pass --ram to fit-models for exact sizing)"

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="menu"):
            yield Label("Tensor Tamer")
            yield Label(f"Detected memory pool: {self.ram:.1f} GB ({self.source})")
            yield Button("Fit models — which HF models fit this memory", id="fit")
            yield Button("Inspect model config — search HF, view config.json specs", id="config")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "fit":
            self.push_screen(
                FitModelsScreen(
                    ram=self.ram,
                    budget_pct=0.85,
                    ctx=8192,
                    slots=1,
                    runtime=1.0,
                    kv8=False,
                    library=DEFAULT_LIBRARY,
                    quant="Q4_K_M",
                    search="",
                    limit=40,
                )
            )
        elif event.button.id == "config":
            self.push_screen(ModelConfigScreen(search="", token=None, raw=False))


def run_menu() -> None:
    MenuApp().run()
