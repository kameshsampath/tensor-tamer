# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Interactive TUI screen for fit-models. Requires the 'tui' dependency group (textual).

Numeric knobs are validated Inputs (textual has no slider widget); every change
re-ranks the table locally from cached model specs — no network re-fetch.
Usable standalone via `fit-models --tui` (FitModelsApp) or from the menu
(`tensor-tamer tui`) as a pushed screen.
"""

from __future__ import annotations

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, LoadingIndicator, Select, Switch

from .detail import ModelDetailScreen, compute_detail
from .fit_models import M_QUANT, collect_specs, size_model
from .guide import GuideScreen
from .serve import serve_hint

SCREEN_CSS = """
#controls { height: auto; padding: 0 1; }
.row { height: auto; }
Label { width: auto; padding: 0 1; }
Input { width: 10; }
DataTable { height: 1fr; }
#status { height: auto; padding: 0 1; color: $accent; }
#serve { height: auto; padding: 0 1; color: $text-muted; }
#loading { height: 1; display: none; }
"""


class FitModelsScreen(Screen):
    """Budget knobs drive the verdicts; the model table re-ranks live."""

    CSS = SCREEN_CSS
    BINDINGS = [
        ("escape", "back", "Back"),
        Binding("f1", "show_guide", "Guide", priority=True),
        Binding("question_mark", "show_guide", "Guide", show=False, priority=True),
    ]

    def __init__(
        self,
        *,
        ram: float,
        budget_pct: float,
        ctx: int,
        slots: int,
        runtime: float,
        kv8: bool,
        library: str,
        quant: str,
        search: str,
        limit: int,
    ):
        super().__init__()
        self.ram = ram
        self.library = library
        self.search = search
        self.limit = limit
        self.specs: list[dict] = []
        self._initial = dict(budget_pct=budget_pct, ctx=ctx, slots=slots, runtime=runtime, kv8=kv8, quant=quant)

    def compose(self) -> ComposeResult:
        yield Header()
        i = self._initial
        with Vertical(id="controls"):
            yield Label(f"Memory pool {self.ram:.1f} GB (detected; override with --ram)")
            with Horizontal(classes="row"):
                yield Input(value=self.search, placeholder="Search, e.g. 'qwen coder'", id="search")
                yield Button("Search", id="search-btn")
                yield Button("Back", id="back-btn")
                yield Select([("gguf", "gguf"), ("mlx", "mlx")], value=self.library, id="library")
                yield Select([(q, q) for q in M_QUANT], value=i["quant"], id="quant")
            with Horizontal(classes="row"):
                yield Label("Budget %")
                yield Input(value=str(round(i["budget_pct"] * 100)), type="number", id="budget")
                yield Label("Context")
                yield Input(value=str(i["ctx"]), type="integer", id="ctx")
                yield Label("Slots")
                yield Input(value=str(i["slots"]), type="integer", id="slots")
                yield Label("Runtime GB")
                yield Input(value=str(i["runtime"]), type="number", id="runtime")
                yield Label("FP8 KV")
                yield Switch(value=i["kv8"], id="kv8")
        yield LoadingIndicator(id="loading")
        yield DataTable(id="table")
        yield Label("", id="serve")
        yield Label("", id="status")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#table", DataTable)
        table.add_columns("Model", "W_GB", "KV_GB", "RAM_GB", "Verdict")
        table.cursor_type = "row"
        self.load_models()

    def action_back(self) -> None:
        if len(self.app.screen_stack) > 1:
            self.app.pop_screen()

    def action_show_guide(self) -> None:
        self.app.push_screen(GuideScreen())

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        repo = str(event.row_key.value) if event.row_key else ""
        if repo:
            self.query_one("#serve", Label).update(serve_hint(repo, self._params()["ctx"], self.library))

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        repo = str(event.row_key.value) if event.row_key else ""
        spec = next((s for s in self.specs if s["repo"] == repo), None)
        if not spec:
            return
        p = self._params()
        detail = compute_detail(
            spec,
            ram=self.ram,
            budget_pct=p["budget_pct"],
            ctx=p["ctx"],
            slots=p["slots"],
            runtime=p["runtime"],
            kv8=p["kv8"],
            quant=self.query_one("#quant", Select).value,
            library=self.library,
        )
        self.app.push_screen(ModelDetailScreen(detail))

    @work(exclusive=True, thread=True)
    def load_models(self) -> None:
        self.app.call_from_thread(self._set_loading, True)
        quant = self.query_one("#quant", Select).value
        try:
            self.specs = collect_specs(self.library, self.search, self.limit, quant)
        finally:
            self.app.call_from_thread(self._finish_load)

    def _set_loading(self, on: bool) -> None:
        self.query_one("#loading", LoadingIndicator).display = on

    def _finish_load(self) -> None:
        self._set_loading(False)
        self.refresh_table()

    def _num(self, wid: str, cast, fallback, lo=None, hi=None):
        try:
            v = cast(self.query_one(f"#{wid}", Input).value)
        except ValueError, TypeError:
            return fallback
        if lo is not None:
            v = max(lo, v)
        if hi is not None:
            v = min(hi, v)
        return v

    def _params(self) -> dict:
        i = self._initial
        return dict(
            budget_pct=self._num("budget", float, round(i["budget_pct"] * 100), lo=1, hi=100) / 100,
            ctx=self._num("ctx", int, i["ctx"], lo=512),
            slots=self._num("slots", int, i["slots"], lo=1),
            runtime=self._num("runtime", float, i["runtime"], lo=0),
            kv8=self.query_one("#kv8", Switch).value,
        )

    def refresh_table(self) -> None:
        p = self._params()
        quant = self.query_one("#quant", Select).value
        budget = p["budget_pct"] * self.ram
        rows = [
            size_model(s, ctx=p["ctx"], slots=p["slots"], kv8=p["kv8"], runtime=p["runtime"], budget=budget)
            for s in self.specs
        ]
        rows.sort(key=lambda r: (not r["fits"], r["needed"]))
        table = self.query_one("#table", DataTable)
        table.clear()
        for r in rows[:50]:
            verdict = Text("FITS", style="bold green") if r["fits"] else Text("OVER", style="red")
            table.add_row(r["repo"], f"{r['W']:.1f}", f"{r['KV']:.2f}", f"{r['needed']:.1f}", verdict, key=r["repo"])
        self.query_one("#status", Label).update(
            f"Budget {p['budget_pct']:.0%} of {self.ram:.1f} GB = {budget:.1f} GB · "
            f"context {p['ctx']} · slots {p['slots']} · runtime {p['runtime']} GB · {quant} · "
            f"{sum(1 for r in rows if r['fits'])} of {len(rows)} fit"
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "search-btn":
            self.search = self.query_one("#search", Input).value
            self.load_models()
        elif event.button.id == "back-btn":
            self.action_back()

    def on_input_changed(self, event: Input.Changed) -> None:
        self.refresh_table()

    def on_switch_changed(self, event: Switch.Changed) -> None:
        self.refresh_table()

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "library":
            self.library = event.value
        self.load_models()  # library/quant change what gets fetched and W


class FitModelsApp(App):
    """Standalone wrapper so `fit-models --tui` keeps working."""

    TITLE = "Tensor Tamer"

    def __init__(self, **kwargs):
        super().__init__()
        self._kwargs = kwargs

    def on_mount(self) -> None:
        self.push_screen(FitModelsScreen(**self._kwargs))


def run_tui(**kwargs) -> None:
    FitModelsApp(**kwargs).run()
