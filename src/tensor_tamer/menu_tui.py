# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Unified menu TUI: launch fit-models or model-config from one app.

Requires the 'tui' dependency group (textual). Run via `tensor-tamer tui`.
"""

from __future__ import annotations

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import Button, Footer, Header, Label

from .config_tui import ModelConfigScreen
from .fit_models import DEFAULT_LIBRARY, detect_memory_gb
from .guide import GuideScreen
from .tui import FitModelsScreen


class MenuApp(App):
    """Pick a tool; each opens as a screen with a Back button to the menu."""

    TITLE = "Tensor Tamer"

    BINDINGS = [
        Binding("f1", "show_guide", "Guide", priority=True),
        Binding("question_mark", "show_guide", "Guide", show=False, priority=True),
    ]

    CSS = """
    #menu { height: auto; padding: 1 2; }
    #menu Button { width: 60; margin: 1 0; }
    """

    def __init__(self):
        super().__init__()
        try:
            self.ram, self.source = detect_memory_gb()
        except RuntimeError:
            self.ram, self.source = 16.0, "fallback; detection failed, pass --ram to fit-models for exact sizing"

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="menu"):
            yield Label("Tensor Tamer")
            yield Label(f"Memory pool {self.ram:.1f} GB ({self.source})")
            yield Button("Fit models — which models fit this memory", id="fit")
            yield Button("Model config — search Hugging Face, inspect config.json", id="config")
            yield Label("F1 opens the sizing guide · Esc or Back returns here")
        yield Footer()

    def action_show_guide(self) -> None:
        self.push_screen(GuideScreen())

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
