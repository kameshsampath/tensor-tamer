# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Shared model detail screen for the Tensor Tamer TUI.

Reached by pressing Enter on a model in either the fit-models or the
model-config screen. Shows every parameter used in the sizing math
(guide sections 2-4), the computed RAM_needed / KV_GB / C_max, and the
FITS/over verdict against the detected memory pool.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Header, Label, Static

from .fit_models import BITS, M_QUANT, size_model

SCREEN_CSS = """
#wrap { height: auto; padding: 1 2; }
#verdict { text-style: bold; }
DataTable { height: auto; max-height: 24; }
#hint { color: $text-muted; padding: 0 1; }
"""


def compute_detail(
    spec: dict,
    *,
    ram: float,
    budget_pct: float,
    ctx: int,
    slots: int,
    runtime: float,
    kv8: bool,
    quant: str,
    library: str,
) -> dict:
    """All numbers behind the verdict, per the guide's formulas."""
    budget = budget_pct * ram
    row = size_model(spec, ctx=ctx, slots=slots, kv8=kv8, runtime=runtime, budget=budget)
    B_kv = 1 if kv8 else 2
    kv_budget = budget - spec["W"] - runtime  # guide section 4.2
    denom = 2 * spec["L"] * spec["n_kv"] * spec["d_head"] * B_kv * slots
    c_max = kv_budget * 1e9 / denom if denom and kv_budget > 0 else None
    bits = BITS[quant]
    m_quant = M_QUANT[quant]
    if spec.get("W_source") == "file" and spec.get("P"):
        m_quant = spec["W"] / (spec["P"] / 1e9 * bits / 8)  # implied multiplier of the real file
    return {
        "repo": spec["repo"],
        "fits": row["fits"],
        "RAM_needed": row["needed"],
        "KV_GB": row["KV"],
        "W_GB": spec["W"],
        "W_source": spec["W_source"],
        "P_B": (spec["P"] or 0) / 1e9,
        "bits": bits,
        "m_quant": m_quant,
        "L": spec["L"],
        "n_kv": spec["n_kv"],
        "attn_heads": spec.get("attn_heads"),
        "d_head": spec["d_head"],
        "B_kv": B_kv,
        "C": ctx,
        "S": slots,
        "R": runtime,
        "C_max": c_max,
        "budget": budget,
        "budget_pct": budget_pct,
        "ram": ram,
        "quant": quant,
        "library": library,
    }


class ModelDetailScreen(Screen):
    """One model, all the math, one verdict."""

    CSS = SCREEN_CSS
    BINDINGS = [("escape", "back", "Back")]

    def __init__(self, detail: dict):
        super().__init__()
        self.detail = detail

    def compose(self) -> ComposeResult:
        d = self.detail
        yield Header()
        with Vertical(id="wrap"):
            verdict = Text("FITS", style="bold green") if d["fits"] else Text("OVER BUDGET", style="bold red")
            yield Label(verdict, id="verdict")
            yield Label(
                f"{d['repo']}  —  RAM_needed {d['RAM_needed']:.2f} GB vs budget {d['budget']:.1f} GB "
                f"({d['budget_pct']:.0%} x {d['ram']:.1f} GB pool)"
            )
            yield DataTable(id="params")
            yield Button("Back", id="back-btn")
            yield Static("", id="hint")
        yield Footer()

    def on_mount(self) -> None:
        d = self.detail
        table = self.query_one("#params", DataTable)
        table.add_columns("parameter", "value", "meaning")
        table.cursor_type = "none"
        rows = [
            (
                "W_GB (weights)",
                f"{d['W_GB']:.2f}",
                f"{'exact file size' if d['W_source'] == 'file' else 'P x b/8 x m_quant'}",
            ),
            ("P (params)", f"{d['P_B']:.1f}B", "from safetensors index"),
            ("b (bits/weight)", str(d["bits"]), f"quant {d['quant']}"),
            ("m_quant", f"{d['m_quant']:.3f}", "real vs nominal bits per weight"),
            ("KV_GB", f"{d['KV_GB']:.2f}", "2 x L x n_kv x d_head x C x B_kv x S / 1e9"),
            ("RAM_needed", f"{d['RAM_needed']:.2f} GB", "W + KV + R"),
            ("C_max", f"{d['C_max']:,.0f} tok" if d["C_max"] else "n/a", "max context at this budget (guide 4.2)"),
            ("L layers", str(d["L"]), "num_hidden_layers"),
            ("n_kv", str(d["n_kv"]), "num_key_value_heads (GQA)"),
            ("attn heads", str(d["attn_heads"]), "num_attention_heads"),
            ("d_head", str(d["d_head"]), "head_dim"),
            ("B_kv", str(d["B_kv"]), "2 = FP16, 1 = FP8 KV cache"),
            ("C ctx", str(d["C"]), "context per slot"),
            ("S slots", str(d["S"]), "concurrent sessions"),
            ("R runtime", f"{d['R']:.1f} GB", "engine overhead"),
            ("budget", f"{d['budget']:.1f} GB", f"{d['budget_pct']:.0%} x {d['ram']:.1f} GB pool"),
        ]
        for r in rows:
            table.add_row(*r)
        if d["library"] == "mlx":
            hint = f"serve: mlx_lm / LM Studio with {d['repo']}  |  quick test: mlx_lm.generate --model {d['repo']}"
        else:
            hint = (
                f"serve: lms load {d['repo']} --context-length {d['C']}   "
                f"(ollama: Modelfile 'PARAMETER num_ctx {d['C']}')"
            )
        self.query_one("#hint", Static).update(hint)

    def action_back(self) -> None:
        if len(self.app.screen_stack) > 1:
            self.app.pop_screen()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "back-btn":
            self.action_back()
