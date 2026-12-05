# Tensor Tamer

Tame oversized LLMs to fit your hardware. Memory-sizing math (weights, KV cache, budget rule) plus zero-heavy-dep CLIs that answer "which models fit my machine, and why" — with every number auditable.

## Tools

| Command | What it does |
| --- | --- |
| `fit-models` | Searches Hugging Face live and ranks GGUF/MLX models that fit your memory budget (auto-detects VRAM / unified memory; `--tui` for an interactive slider view) |
| `model-config` | Prints a model's `config.json` sizing specs (layers, KV heads, head_dim, KV bytes/token); `--tui` for a searchable model browser |

## Run

> [!TIP]
> Zero-clone, straight from this repo:
> ```bash
> uvx --from git+https://github.com/kameshsampath/tensor-tamer.git fit-models --search "qwen coder"
> uvx --from git+https://github.com/kameshsampath/tensor-tamer.git model-config Qwen/Qwen2.5-Coder-7B-Instruct
> ```

Or clone and use the project environment:

```bash
git clone https://github.com/kameshsampath/tensor-tamer.git && cd tensor-tamer
uv run fit-models --search "qwen coder"     # memory pool auto-detected, budget 0.85 by default
uv run model-config Qwen/Qwen2.5-Coder-7B-Instruct
```

> [!NOTE]
> The core CLIs need only `click`. The heavy ML stack (torch etc.) lives in the optional `notebooks` group (`uv sync --group notebooks`, for local notebooks — the `notebooks/` dir is git-ignored), and the TUIs in the `tui` group. One menu launches both tools: `uv run --group tui tensor-tamer tui` (or per-tool: `fit-models --tui`, `model-config --tui`; via uvx add `--with textual`).

## Docs

The full math and worked examples live in [docs/model-sizing-guide.md](docs/model-sizing-guide.md): the master equation, quantization multipliers, the 85% budget rule, KV cache sizing, engine overhead, hardware walkthroughs, and a glossary.

## Related tools

- [llmfit](https://github.com/AlexsJones/llmfit) — polished Rust TUI: auto-detects hardware, curated catalog, dynamic quant selection, tok/s estimates. `fit-models` complements it with live HF search, exact file sizes, and transparent per-model math.
- Runtimes: [llama.cpp](https://github.com/ggml-org/llama.cpp), [Ollama](https://ollama.com), [LM Studio](https://lmstudio.ai), [vLLM](https://github.com/vllm-project/vllm), [MLX](https://github.com/ml-explore/mlx)
- Models: [Hugging Face](https://huggingface.co)

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>.
