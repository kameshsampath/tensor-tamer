# Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Shared Hugging Face API helpers (stdlib only) for the tensor-tamer CLIs.

Every GET goes through a small file cache under ``~/.cache/tensor-tamer/hf``
(honours ``XDG_CACHE_HOME``) so a second run inside the TTL window costs no
network. The default TTL is one hour; ``TENSOR_TAMER_CACHE_TTL`` overrides it
and a TTL of 0 disables the cache (``--no-cache`` on the CLIs).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
USER_AGENT = "tensor-tamer/0.1"
CACHE_TTL_ENV = "TENSOR_TAMER_CACHE_TTL"
DEFAULT_CACHE_TTL = 3600  # 1 hour

_cache_ttl = int(os.environ.get(CACHE_TTL_ENV, DEFAULT_CACHE_TTL))


def configure_cache(ttl: int | None = None) -> int:
    """Set the cache TTL in seconds (0 disables the cache); return the TTL in use."""
    global _cache_ttl
    if ttl is not None:
        _cache_ttl = max(0, int(ttl))
    return _cache_ttl


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(base) / "tensor-tamer" / "hf"


def _cache_file(url: str, token: str | None) -> Path:
    digest = hashlib.sha256(url.encode()).hexdigest()
    # Gated content is cached per token so a private config never resurfaces
    # for a later unauthenticated run.
    if token:
        digest = f"{digest}-auth{hashlib.sha256(token.encode()).hexdigest()[:8]}"
    return cache_dir() / f"{digest}.body"


def _cache_read(path: Path) -> bytes | None:
    if _cache_ttl <= 0:
        return None
    try:
        if time.time() - path.stat().st_mtime > _cache_ttl:
            return None
        return path.read_bytes()
    except OSError:
        return None


def _cache_write(path: Path, body: bytes) -> None:
    if _cache_ttl <= 0:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent)
        with os.fdopen(fd, "wb") as f:
            f.write(body)
        os.replace(tmp, path)
    except OSError:
        pass  # a broken cache must never break a fetch


def _headers(token: str | None = None) -> dict:
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _get(url: str, *, headers: dict, timeout: int, token: str | None = None) -> bytes:
    """GET a URL body, served from the TTL cache when an entry is still fresh."""
    cached = _cache_file(url, token)
    hit = _cache_read(cached)
    if hit is not None:
        return hit
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    _cache_write(cached, body)
    return body


def get_json(url: str, timeout: int = 30) -> dict | list:
    return json.loads(_get(url, headers=_headers(), timeout=timeout))


def hf_models(library: str, search: str, limit: int) -> list:
    params = {
        "pipeline_tag": "text-generation",
        "library": library,
        "sort": "downloads",
        "direction": -1,
        "limit": limit,
        **({"search": search} if search else {}),
    }
    # Sorted so the cache key depends on the parameters, never on their order.
    return get_json(f"{HF}/api/models?{urllib.parse.urlencode(sorted(params.items()))}")


def hf_raw(repo: str, path: str, ref: str = "main", token: str | None = None) -> bytes | None:
    url = f"{HF}/{repo}/raw/{ref}/{path}"
    try:
        return _get(url, headers=_headers(token), timeout=30, token=token)
    except Exception:
        return None


def fetch_hf_config(model: str, ref: str = "main", token: str | None = None) -> dict:
    url = f"{HF}/{model}/raw/{ref}/config.json"
    try:
        body = _get(url, headers=_headers(token), timeout=15, token=token)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} fetching {url}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error fetching {url}: {exc.reason}") from exc
    try:
        return json.loads(body)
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
