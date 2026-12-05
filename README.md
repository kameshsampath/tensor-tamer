# Tensor Tamer

Tame oversized LLMs to fit your hardware. (Package name: `tensor-tamer`.) Memory-sizing math (weights, KV cache, budget rule) plus zero-heavy-dep CLIs that answer "which models fit my machine, and why" — with every number auditable.

## Tools

| Command | What it does |
| --- | --- |
| `fit-models` | Searches Hugging Face live and ranks GGUF/MLX models that fit your memory budget (auto-detects VRAM / unified memory, 0.85 budget by default) |
| `model-config` | Prints a model's `config.json` sizing specs (layers, KV heads, head_dim, KV bytes/token) |
| `tensor-tamer tui` | Interactive menu hosting both tools as screens (fit table with live budget knobs + serve hints; model browser with config.json specs) |

## Run

> [!TIP]
> Zero-clone, straight from this repo:
> ```bash
> uvx --from git+https://github.com/kameshsampath/tensor-tamer.git fit-models --search "qwen coder"
> uvx --from git+https://github.com/kameshsampath/tensor-tamer.git model-config Qwen/Qwen2.5-Coder-7B-Instruct
> uvx --with textual --from git+https://github.com/kameshsampath/tensor-tamer.git tensor-tamer tui
> ```

Or clone and use the project environment:

```bash
git clone https://github.com/kameshsampath/tensor-tamer.git && cd tensor-tamer
uv run fit-models --search "qwen coder"        # memory pool auto-detected, --ram to override
uv run model-config Qwen/Qwen2.5-Coder-7B-Instruct
uv run --group tui tensor-tamer tui            # menu; or --tui shorthand; per-tool: fit-models --tui / model-config --tui
```

`--library` defaults to `mlx` on macOS and `gguf` elsewhere. In the TUI, Esc / Back returns to the menu and F1 opens the sizing guide; picking a model shows the `lms` serve command for the current context setting.

## Serve the model you picked

The detail screen prints the command for the context length it just sized. LM Studio's `lms` CLI is the canonical form:

```bash
lms load Qwen/Qwen2.5-Coder-7B-Instruct --context-length 16384
lms chat                      # talk to the loaded model
lms server start              # OpenAI-compatible API on localhost:1234
```

Alternatives, when you would rather not use LM Studio: `mlx_lm.generate --model <repo>` for MLX repos on Apple Silicon, or an Ollama Modelfile with `PARAMETER num_ctx <C>` for GGUF. Always pass the context length the sizing math produced — the engine default is usually larger than your budget allows.

## Caching

Hugging Face responses (search results, `config.json`, file listings) are cached for 1 hour under `~/.cache/tensor-tamer/hf` (honours `XDG_CACHE_HOME`), so re-ranking in the TUI costs no network. Entries are keyed by the exact request — search term, library, limit, repo and ref — so a different query always fetches fresh. Override with `TENSOR_TAMER_CACHE_TTL=<seconds>` or bypass a run with `--no-cache`.

> [!NOTE]
> The core CLIs need only `click`. The heavy ML stack (torch etc.) lives in the optional `notebooks` group (`uv sync --group notebooks`, for local notebooks — the `notebooks/` dir is git-ignored), and the TUIs in the `tui` group (textual).

## Docs

The full math and worked examples live in [docs/model-sizing-guide.md](docs/model-sizing-guide.md): the master equation, quantization multipliers, the 85% budget rule, KV cache sizing, engine overhead, hardware walkthroughs, and a glossary. Both CLIs link to it from `--help`, and F1 opens the same summary inside the TUI.

## Related tools

- [llmfit](https://github.com/AlexsJones/llmfit) — polished Rust TUI: auto-detects hardware, curated catalog, dynamic quant selection, tok/s estimates. `fit-models` complements it with live HF search, exact file sizes, and transparent per-model math.
- Runtimes: [llama.cpp](https://github.com/ggml-org/llama.cpp), [Ollama](https://ollama.com), [LM Studio](https://lmstudio.ai), [vLLM](https://github.com/vllm-project/vllm), [MLX](https://github.com/ml-explore/mlx)
- Models: [Hugging Face](https://huggingface.co)

## Development

```bash
uv sync                 # core env (click only)
uvx pre-commit run -a   # ruff check --fix + ruff format + whitespace/toml/yaml hooks
```

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 Kamesh Sampath (@kameshsampath) <kamesh.sampath@hotmail.com>.
