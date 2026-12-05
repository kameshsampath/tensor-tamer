# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Shared Hugging Face API helpers (stdlib only) for the tensor-tamer CLIs."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

HF = "https://huggingface.co"
USER_AGENT = "tensor-tamer/0.1"


def get_json(url: str, timeout: int = 30) -> dict | list:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def hf_models(library: str, search: str, limit: int) -> list:
    q = urllib.parse.urlencode(
        {
            "pipeline_tag": "text-generation",
            "library": library,
            "sort": "downloads",
            "direction": -1,
            "limit": limit,
            **({"search": search} if search else {}),
        }
    )
    return get_json(f"{HF}/api/models?{q}")


def hf_raw(repo: str, path: str, ref: str = "main", token: str | None = None) -> bytes | None:
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"{HF}/{repo}/raw/{ref}/{path}", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()
    except Exception:
        return None


def fetch_hf_config(model: str, ref: str = "main", token: str | None = None) -> dict:
    url = f"{HF}/{model}/raw/{ref}/config.json"
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} fetching {url}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error fetching {url}: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Response from {url} is not valid JSON (gated repo? pass a token): {exc}") from exc


def extract_sizing_specs(cfg: dict) -> dict:
    text_cfg = cfg.get("text_config", cfg)

    layers = cfg.get("num_hidden_layers") or text_cfg.get("num_hidden_layers")
    kv_heads = cfg.get("num_key_value_heads") or text_cfg.get("num_key_value_heads")
    attn_heads = cfg.get("num_attention_heads") or text_cfg.get("num_attention_heads")
    hidden_size = cfg.get("hidden_size") or text_cfg.get("hidden_size")
    max_ctx = cfg.get("max_position_embeddings") or text_cfg.get("max_position_embeddings")

    head_dim = cfg.get("head_dim") or text_cfg.get("head_dim")
    if head_dim is None and hidden_size and attn_heads:
        head_dim = hidden_size // attn_heads

    archs = cfg.get("architectures") or []
    kv_bytes_per_token_fp16 = (
        2 * layers * kv_heads * head_dim * 2 if all(v is not None for v in (layers, kv_heads, head_dim)) else None
    )

    return {
        "architecture": archs[0] if archs else None,
        "layers": layers,
        "kv_heads": kv_heads,
        "attn_heads": attn_heads,
        "hidden_size": hidden_size,
        "head_dim": head_dim,
        "max_context_window": max_ctx,
        "has_vision_config": "vision_config" in cfg,
        "fp16_kv_bytes_per_token": kv_bytes_per_token_fp16,
    }
