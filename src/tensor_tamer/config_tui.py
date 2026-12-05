# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Interactive model-config screen: search HF, browse a paginated list, inspect config.json.

Requires the 'tui' dependency group (textual). The CLI output is unchanged;
this screen shows the same extracted specs as `model-config`.
"""

from __future__ import annotations

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, LoadingIndicator, Static

from .detail import ModelDetailScreen, compute_detail
from .fit_models import DEFAULT_LIBRARY, detect_memory_gb, fetch_model_specs
from .guide import GuideScreen
from .hf import hf_models

PAGE = 25
FETCH_LIMIT = 200

SCREEN_CSS = """
#controls { height: auto; padding: 0 1; }
.row { height: auto; }
Label { width: auto; padding: 0 1; }
Input { width: 30; }
DataTable { height: 1fr; }
#loading { height: 1; display: none; }
"""


class ModelConfigScreen(Screen):
    """Search Hugging Face, pick a model, see its sizing specs."""

    CSS = SCREEN_CSS
    BINDINGS = [
        ("escape", "back", "Back"),
        Binding("f1", "show_guide", "Guide", priority=True),
        Binding("question_mark", "show_guide", "Guide", show=False, priority=True),
    ]

    def __init__(self, *, search: str = "", token: str | None = None, raw: bool = False):
        super().__init__()
        self.search = search
        self.token = token
        self.raw = raw
        self.models: list[dict] = []
        self.page = 0

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="controls"):
            with Horizontal(classes="row"):
                yield Input(value=self.search, placeholder="Search models, e.g. 'Qwen2.5'", id="search")
                yield Button("Search", id="search-btn")
                yield Button("Back", id="back-btn")
                yield Button("Prev", id="prev")
                yield Button("Next", id="next")
                yield Label("", id="page-label")
            yield LoadingIndicator(id="loading")
        yield DataTable(id="table")
        yield Static("Press Enter for the full sizing breakdown.", id="details")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#table", DataTable)
        table.add_columns("model", "downloads")
        table.cursor_type = "row"
        self.search_models()

    def action_back(self) -> None:
        if len(self.app.screen_stack) > 1:
            self.app.pop_screen()

    def action_show_guide(self) -> None:
        self.app.push_screen(GuideScreen())

    @work(exclusive=True, thread=True)
    def search_models(self) -> None:
        self.app.call_from_thread(self._set_loading, True)
        try:
            self.models = hf_models("", self.search, FETCH_LIMIT)
        except Exception as exc:
            self.models = []
            self.app.call_from_thread(self._show_error, str(exc))
        finally:
            self.app.call_from_thread(self._finish_load)

    @work(exclusive=True, thread=True)
    def open_detail(self, repo: str) -> None:
        self.app.call_from_thread(self._set_loading, True)
        try:
            spec = fetch_model_specs(repo, library=DEFAULT_LIBRARY, quant="Q4_K_M")
            ram, _source = detect_memory_gb()
            if not spec:
                raise RuntimeError("no readable config.json or weight files to size")
            detail = compute_detail(
                spec,
                ram=ram,
                budget_pct=0.85,
                ctx=8192,
                slots=1,
                runtime=1.0,
                kv8=False,
                quant="Q4_K_M",
                library=DEFAULT_LIBRARY,
            )
            self.app.call_from_thread(self.app.push_screen, ModelDetailScreen(detail))
        except RuntimeError as exc:
            self.app.call_from_thread(self._show_error, f"{repo}: {exc}")
        finally:
            self.app.call_from_thread(self._set_loading, False)

    def _set_loading(self, on: bool) -> None:
        self.query_one("#loading", LoadingIndicator).display = on

    def _finish_load(self) -> None:
        self._set_loading(False)
        self.page = 0
        self.refresh_table()

    def _show_error(self, msg: str) -> None:
        self.query_one("#details", Static).update(Text(f"Error: {msg}", style="bold red"))

    def refresh_table(self) -> None:
        table = self.query_one("#table", DataTable)
        table.clear()
        start = self.page * PAGE
        for m in self.models[start : start + PAGE]:
            table.add_row(m.get("id", "?"), str(m.get("downloads", "?")), key=m.get("id"))
        pages = max(1, (len(self.models) + PAGE - 1) // PAGE)
        count = len(self.models)
        self.query_one("#page-label", Label).update(
            f"Page {self.page + 1} of {pages} · {count} model{'s' if count != 1 else ''}"
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "search-btn":
            self.search = self.query_one("#search", Input).value
            self.search_models()
        elif event.button.id == "back-btn":
            self.action_back()
        elif event.button.id == "prev":
            self.page = max(0, self.page - 1)
            self.refresh_table()
        elif event.button.id == "next":
            pages = max(1, (len(self.models) + PAGE - 1) // PAGE)
            self.page = min(pages - 1, self.page + 1)
            self.refresh_table()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        repo = str(event.row_key.value) if event.row_key else ""
        if repo:
            self.open_detail(repo)


class ModelConfigApp(App):
    """Standalone wrapper so `model-config --tui` keeps working."""

    TITLE = "Tensor Tamer"

    def __init__(self, **kwargs):
        super().__init__()
        self._kwargs = kwargs

    def on_mount(self) -> None:
        self.push_screen(ModelConfigScreen(**self._kwargs))


def run_config_tui(**kwargs) -> None:
    ModelConfigApp(**kwargs).run()
