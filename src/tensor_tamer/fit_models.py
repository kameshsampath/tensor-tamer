# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""fit-models: list Hugging Face models that fit a memory budget.

Formulas are from docs/model-sizing-guide.md:
  W  = file size if a quant file exists, else P * b/8 * m
  KV = 2 * L * n_kv * d_head * C * B_kv * S / 1e9
  fits when W + KV + R <= budget_pct * ram

The memory pool (--ram) auto-detects when omitted: unified memory on macOS,
VRAM on Linux hosts with an NVIDIA GPU, system RAM otherwise. All values are
decimal GB, per the guide's unit convention.
"""

from __future__ import annotations

import json
import platform
import subprocess

import click

from .hf import configure_cache, get_json, hf_models, hf_raw

HF = "https://huggingface.co"
M_QUANT = {"Q8_0": 1.06, "Q6_K": 1.28, "Q5_K_M": 1.35, "Q4_K_M": 1.23, "Q3_K_M": 1.5, "Q2_K": 1.7}
BITS = {"Q8_0": 8, "Q6_K": 6, "Q5_K_M": 5, "Q4_K_M": 4, "Q3_K_M": 3, "Q2_K": 2}
DEFAULT_LIBRARY = "mlx" if platform.system() == "Darwin" else "gguf"
GUIDE = (
    "docs/model-sizing-guide.md (https://github.com/kameshsampath/tensor-tamer/blob/main/docs/model-sizing-guide.md)"
)


def detect_memory_gb() -> tuple[float, str]:
    """Return (decimal GB, source description) for the serving memory pool."""
    system = platform.system()
    if system == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            return int(out) / 1e9, "macOS unified memory via sysctl"
        except Exception:
            pass
    if system == "Linux":
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            mib = max(float(line) for line in out.splitlines() if line.strip())
            return mib * 1048576 / 1e9, "NVIDIA VRAM via nvidia-smi"
        except Exception:
            pass
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return float(line.split()[1]) * 1024 / 1e9, "system RAM from /proc/meminfo"
        except Exception:
            pass
    raise RuntimeError(
        "could not detect the memory pool; pass --ram: VRAM in GB on a GPU PC, unified memory in GB on a Mac"
    )


def fetch_model_specs(repo: str, *, library: str, quant: str) -> dict | None:
    """Fetch a repo's weight size and KV-relevant config. None if not sizable."""
    cfg_raw = hf_raw(repo, "config.json")
    if not cfg_raw:
        return None
    try:
        cfg = json.loads(cfg_raw)
    except json.JSONDecodeError:
        return None
    text = cfg.get("text_config", cfg)  # VLMs nest the LLM config
    L = text.get("num_hidden_layers")
    n_kv = text.get("num_key_value_heads")
    attn_heads = text.get("num_attention_heads")
    d_head = text.get("head_dim")
    if d_head is None:
        hidden = text.get("hidden_size")
        attn = text.get("num_attention_heads")
        if hidden and attn:
            d_head = hidden // attn
    if not (L and n_kv and d_head):
        return None
    idx = hf_raw(repo, "model.safetensors.index.json")
    P = None
    if idx:
        try:
            P = json.loads(idx).get("metadata", {}).get("total_size", 0) / 2  # param count (BF16 = 2 bytes/param)
        except json.JSONDecodeError:
            P = None
    W = None
    W_source = "formula"
    try:
        files = get_json(f"{HF}/api/models/{repo}/tree/main?recursive=false")
        if library == "mlx":
            # MLX repos ship one safetensors file per quant variant; smallest is the lowest quant
            # (endswith excludes model.safetensors.index.json)
            qfiles = sorted(
                (f for f in files if f["path"].endswith(".safetensors")),
                key=lambda f: f.get("size", 0),
            )[:1]
        else:
            qfiles = [f for f in files if f["path"].endswith(".gguf") and quant in f["path"].upper()]
        if qfiles:
            W = sum(f.get("size", 0) for f in qfiles) / 1e9
            W_source = "file"
    except Exception:
        pass
    if W is None:
        if not P:
            return None
        W = P / 1e9 * BITS[quant] / 8 * M_QUANT[quant]
    return {
        "repo": repo,
        "W": W,
        "W_source": W_source,
        "P": P,
        "L": L,
        "n_kv": n_kv,
        "attn_heads": attn_heads,
        "d_head": d_head,
    }


def size_model(spec: dict, *, ctx: int, slots: int, kv8: bool, runtime: float, budget: float) -> dict:
    """Compute KV/total/fit for a spec at the given serving parameters."""
    B_kv = 1 if kv8 else 2
    KV = 2 * spec["L"] * spec["n_kv"] * spec["d_head"] * ctx * B_kv * slots / 1e9
    needed = spec["W"] + KV + runtime
    return {**spec, "KV": KV, "needed": needed, "fits": needed <= budget}


def collect_specs(library: str, search: str, limit: int, quant: str) -> list[dict]:
    models = hf_models(library, search, limit)
    specs = []
    for m in models:
        try:
            s = fetch_model_specs(m["id"], library=library, quant=quant)
        except Exception:
            continue  # one bad repo must not kill the run
        if s:
            specs.append(s)
    return specs


@click.command(
    help="List Hugging Face models that fit a memory budget.",
    epilog=f"Full math and worked examples: {GUIDE} (sections 2-4)",
)
@click.option(
    "--ram",
    type=float,
    default=None,
    help="Memory pool in GB: VRAM on a discrete-GPU PC, unified memory on a Mac (not total "
    "system RAM); detected when omitted",
)
@click.option(
    "--budget-pct",
    type=click.FloatRange(0.01, 1.0),
    default=0.85,
    show_default=True,
    help="Fraction of the memory pool to budget; the guide's default is 0.85",
)
@click.option("--ctx", type=int, default=8192, show_default=True, help="Context per slot, in tokens")
@click.option("--slots", type=int, default=1, show_default=True, help="Slots serving at once")
@click.option("--runtime", type=float, default=1.0, show_default=True, help="Engine overhead, in GB")
@click.option("--kv8", is_flag=True, default=False, help="Use an FP8 KV cache (halves KV memory)")
@click.option(
    "--library",
    type=click.Choice(["gguf", "mlx"]),
    default=DEFAULT_LIBRARY,
    show_default=True,
    help="Model file format; mlx on macOS, gguf elsewhere",
)
@click.option(
    "--quant",
    type=click.Choice(list(M_QUANT)),
    default="Q4_K_M",
    show_default=True,
    help="GGUF quantization to size for",
)
@click.option("--search", default="", help="Optional text search, e.g. 'qwen coder'")
@click.option("--limit", type=int, default=40, show_default=True, help="Maximum repos to evaluate")
@click.option(
    "--no-cache",
    is_flag=True,
    default=False,
    help="Ignore cached Hugging Face responses (1h TTL by default; override with TENSOR_TAMER_CACHE_TTL)",
)
@click.option("--tui", is_flag=True, default=False, help="Interactive table UI (needs the 'tui' dependency group)")
def main(ram, budget_pct, ctx, slots, runtime, kv8, library, quant, search, limit, no_cache, tui):
    if no_cache:
        configure_cache(0)
    if ram is None:
        try:
            ram, source = detect_memory_gb()
        except RuntimeError as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(f"Detected memory pool: {ram:.1f} GB ({source})")
    budget = budget_pct * ram

    if tui:
        try:
            from .tui import run_tui
        except ImportError:
            raise click.ClickException(
                "the TUI needs the 'tui' dependency group: "
                "uv run --group tui fit-models --tui  (or: uvx --with textual --from git+... fit-models --tui)"
            ) from None
        run_tui(
            ram=ram,
            budget_pct=budget_pct,
            ctx=ctx,
            slots=slots,
            runtime=runtime,
            kv8=kv8,
            library=library,
            quant=quant,
            search=search,
            limit=limit,
        )
        return

    click.echo(
        f"Budget: {budget_pct:.0%} of {ram:.1f} GB = {budget:.1f} GB · "
        f"context {ctx} · slots {slots} · runtime {runtime} GB"
    )
    try:
        specs = collect_specs(library, search, limit, quant)
    except Exception as exc:
        raise click.ClickException(f"failed to list models from Hugging Face: {exc}") from exc
    rows = [size_model(s, ctx=ctx, slots=slots, kv8=kv8, runtime=runtime, budget=budget) for s in specs]
    rows.sort(key=lambda r: (not r["fits"], r["needed"]))
    click.echo(f"{'Model':<55} {'W_GB':>7} {'KV_GB':>7} {'RAM_GB':>7}  Verdict")
    for r in rows[:20]:
        click.echo(
            f"{r['repo']:<55} {r['W']:>7.1f} {r['KV']:>7.2f} {r['needed']:>7.1f}  {'FITS' if r['fits'] else 'OVER'}"
        )
    n_fit = sum(1 for r in rows if r["fits"])
    click.echo(f"\n{n_fit} of {len(rows)} candidates fit the budget.")


if __name__ == "__main__":
    main()
