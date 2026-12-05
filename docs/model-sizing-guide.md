# Private AI Memory & Model Sizing Reference Guide

Capacity formulas, KV cache math, hardware examples, and deployment limits for self-hosted LLMs and VLMs.

---

## 1. Why memory sizing comes first

With a public API, someone else worries about hardware. In private AI you own the problem. The tiers differ, but none of them bend. A MacBook with a 4-bit model in MLX has one pool of unified memory. A PC with an NVIDIA card has two pools: a small fast one in VRAM, a bigger slower one in system RAM. Which pool your weights land in decides your speed. A rack of H100s running vLLM has more of everything and still runs out. The limits are fixed in all three. You cannot autoscale your laptop.

Do the math before you deploy, for three reasons.

**Crashes are not graceful.** When a GPU runs out of memory, it does not slow down. The process dies with a CUDA out-of-memory error.

**Apple Silicon swaps badly.** CPU and GPU share one pool. When allocations cross the RAM limit, macOS spills to the SSD. Swap runs at a few GB per second; the unified bus runs at hundreds. Generation drops from 30 tokens per second to a crawl.

**Memory decides latency.** Time-to-first-token (TTFT) depends on prefill compute. Time-per-output-token (TPOT) depends on memory bandwidth during decoding. Keep the KV cache in fast memory and both stay predictable.

---

## 2. The master equation

A model in memory needs three things: weights, KV cache, and room for the engine to work.

$$
\text{RAM}_{\text{needed}} = W_{\text{GB}} + \text{KV}_{\text{GB}} + R_{\text{GB}}
$$

### 2.1 Weights

$$
W_{\text{GB}} = P_{\text{billions}} \times \frac{b_{\text{weight}}}{8} \times m_{\text{quant}}
$$

| Symbol | Meaning | Typical values |
| --- | --- | --- |
| \(P_{\text{billions}}\) | Parameters, in decimal billions | 7, 9, 70, 405 |
| \(b_{\text{weight}}\) | Bits per parameter | 16 (BF16), 8 (FP8/INT8), 4 (Q4/AWQ) |
| \(m_{\text{quant}}\) | Quantization overhead multiplier | 1.06 to 1.40, see below |

### 2.2 The other two terms

Weights are the term you control by choosing a file. The other two have their own sections. The KV cache ([section 4](#4-the-kv-cache)) is the dynamic term. It grows with context length and concurrent users. You tune it with context caps, KV precision, and slot counts. The runtime ([section 5](#5-engine-overhead)) is the engine's scratch space, tuned mainly by choosing the engine. This section works through the weights.

### 2.3 What is quantization?

Both remaining knobs in the weight formula, \(b_{\text{weight}}\) and \(m_{\text{quant}}\), come from quantization, so it is worth defining. A trained model stores each weight as a 16-bit number. Quantization rewrites those numbers in fewer bits: 8-bit, 4-bit, even 2-bit. Fewer bits means a smaller file, more weights in memory, and faster decoding, at some cost in accuracy. It works because most weights are small numbers clustered near zero. The trick is keeping enough range information, so every scheme stores a small scale factor alongside each block of weights. That scale metadata is the overhead \(m_{\text{quant}}\) accounts for. A 4-bit model is roughly a quarter the size of the 16-bit original. It is not the same model, but a good 4-bit quant is close enough that most users never notice.

### 2.4 The multiplier, by format

| Format | \(m_{\text{quant}}\) | Exact part | What makes it vary |
| --- | --- | --- | --- |
| Q8\_0, INT8, FP8 | 1.06 | \(8 + 16/32 = 8.5\) bits per weight. | Nothing: uniform quantization, flat ratio. |
| MLX 4-bit | 1.125 | \(4 + 32/64 = 4.5\) bits per weight. Verified at 4.28 GB. | Nothing: every tensor quantized the same way. |
| AWQ, GPTQ (group 128) | 1.06 to 1.10 | \(4 + 32/128 = 4.25\) bits per weight. | Whether `lm_head` and embeddings stay FP16, a per-repo choice, and vocabulary size. |
| Q4\_K\_M | 1.20 to 1.25 | Q4_K base mixed with fixed Q6_K/Q8 tensor types. | Each model's share of those tensors: verified 1.23 (7B) and 1.21 (70B). |
| 4-bit VLM | 1.25 to 1.35 | The text model's 4-bit base. | The vision tower's size relative to the LLM. |
| Q2\_K, Q3\_K\_M | 1.25 to 1.40 | \(2 + 32/64 = 2.5\) bits per weight, so 1.25 at best. | Which tensors must stay at higher precision to survive at all. |

A "4-bit" model never costs half a byte per parameter. The multiplier is just the ratio of real to nominal bits per weight:

$$
m_{\text{quant}} = \frac{\text{real bits per weight}}{\text{nominal bits}}
$$

Every scheme stores a small FP16 scale (and often a zero-point) alongside a block of weights: 16 to 32 bits per 32 or 64 weights is 0.25 to 0.5 bits per weight. Mixtures like Q4_K_M add more by keeping the sensitive tensors at 6 to 8 bits. Where the scheme is fixed, the ratio is exact: MLX 4-bit is 1.125, always. Where the quantizer chooses how much stays in high precision, the ratio varies per model, so the row carries a small spread. The verified Q4_K_M files land at 1.21 and 1.23. That per-model choice is the one thing the ratio cannot predict in advance, and the reason the file size is the final answer.

Two cautions. The decimal GB vs binary GiB gap is a unit translation, not overhead. Compute in decimal GB and divide by 1.0737 only when reading a GiB-based tool, or you will double-count 7%. And when estimating from the formula alone, take the top of a format's row (1.25 for Q4\_K\_M, 1.35 for a 4-bit VLM). Safety margin is a different job and belongs to the budget rule in [section 3](#3-the-budget-rule). Stack conservatisms and you will refuse deployments that would have fit.

The "4-bit" files in a GGUF repo are not all equal:

- **Q4_0**: the original. Plain blocks, one scale each. Smallest and fastest, crudest quality.
- **Q4_K_M**: Q4_K with Q6_K kept on the sensitive layers. About 10% larger, clearly better. The recommended default.
- **Below 4-bit**: switch to I-quants (IQ4_XS, IQ3_M) on NVIDIA and AMD. `Q4_0_4_4`-style files are a Q4_0 re-pack designed for Apple Silicon; elsewhere, prefer the standard formats.

**GGUF vs MLX:** not quantization schemes, file formats. GGUF is the llama.cpp format and runs anywhere (llama.cpp, Ollama, LM Studio), GPUs included. MLX is Apple Silicon only (`mlx-community` repos, `mlx-lm` or LM Studio). Same model, same math. Pick the format your runtime speaks and read the file size as before.

### 2.5 File size beats formula

If you can see the weight file, do not compute its size, read it. A 42 GB `.gguf` file needs 42 GB for weights. The file already contains every scale factor, zero-point, and padding byte, so skip the formula and the multiplier entirely. The formula is for planning before you pick a repo; the file size is for everything after.

How to look up a weight file size, step by step, using Qwen2.5-Coder-7B-Instruct as the example:

1. Go to [huggingface.co](https://huggingface.co) and search for the model name plus **GGUF**: `Qwen2.5-Coder-7B-Instruct GGUF`. Publishers ship the raw checkpoint as `safetensors` shards. The quants you will actually run come from GGUF repos.
2. Pick a repo with one file per quant. The publisher's own repo ending in `-GGUF` is the first choice; community quantizers (bartowski, MaziyarPanahi, tensorblock) are equally reliable. In the example, [Qwen/Qwen2.5-Coder-7B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF) is the publisher's own repo.
3. Open the **Files and versions** tab. You will see one file per quantization, named after the format, for example `Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf`.
4. Read the size next to the quant you plan to run, and use it directly as \(W_{\text{GB}}\). Example rows from that repo:

| File | Quant | Size | Use as |
| --- | --- | --- | --- |
| `Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf` | Q4\_K\_M | 4.68 GB | \(W_{\text{GB}} = 4.68\) |
| `Qwen2.5-Coder-7B-Instruct-Q8_0.gguf` | Q8\_0 | 8.10 GB | \(W_{\text{GB}} = 8.10\) |

The same lookup works for MLX (search for the model name plus **MLX**) and for `safetensors` shards (open the publisher's repo and add up the shard sizes).

The file names also answer "what bits per parameter are available?" Bits per parameter is not a property of the model but of the file you run, and the available options are the published quants. Where they live differs by format:

- **GGUF:** one repo holds every quant. The Files tab is the complete menu, sizes included.
- **MLX, AWQ, GPTQ, FP8:** one repo per precision (`...-4bit`, `...-AWQ`, `...-FP8`). The menu is the list of sibling repos from your search; each repo holds one file.

`config.json` will not list your options; it describes the model as trained, usually BF16. And the numbers are nominal: metadata makes the real width a bit higher (Q4_K_M is about 4.8 bits per weight, Q8_0 about 8.5), which is one more reason the file size beats the formula.

### 2.6 Picking the right precision

You do not pick the bit width for quality. You pick it for memory, then take the best quality that fits. Work backwards from the budget:

1. **Compute your weight budget.** Budget for weights = 0.85 × available memory − KV cache − runtime (see [section 3](#3-the-budget-rule)). That number sets the ceiling, not preference.
2. **Take the highest precision that fits the ceiling**, in order: Q8_0, then Q6_K, then Q5_K_M, then Q4_K_M. Quality loss is monotonic; memory is the only thing pushing you down.
3. **Treat Q4_K_M as the floor for coding and reasoning work.** Above it the differences are subtle; below it they start to show. A smaller model at Q4_K_M usually beats a bigger model at Q2.
4. **Go below 4-bit for one reason only:** you must fit a bigger model into the same memory. Prefer I-quants (IQ4_XS, IQ3_M) on NVIDIA and AMD, and test on your own workload before committing.
5. **Let your runtime narrow the menu first.** vLLM wants AWQ/GPTQ/FP8, llama.cpp and MLX want GGUF/MLX, H100-class GPUs run FP8 natively. Pick the format, then the highest precision that fits.

Shortcut: Q8_0 on big-RAM Macs, FP8 on server GPUs, Q4_K_M everywhere else, sub-4-bit only as a tested last resort.

---

## 3. The budget rule

Never deploy at 100% of computed capacity. Fragmentation, driver overhead, and traffic spikes will eat the rest. Plan to stay at or below 85% of physical memory.

Which memory? The pool you serve from, not the biggest number on the spec sheet. On a PC with a discrete GPU, that is **VRAM**: read it with `nvidia-smi` (or `nvidia-smi -q` for the exact figure), and budget $0.85 \times$ VRAM. System RAM is a separate pool and only counts if you deliberately offload layers to the CPU. On a Mac, there is one pool, **unified memory**: read it with `powermetrics` or Activity Monitor, and budget $0.85 \times$ total, then check the wired-memory cap (Example B). On a server, it is the GPU pool per node. A machine with 16 GB RAM and 16 GB VRAM budgets 13.6 GB from VRAM for a GPU deployment, and 13.6 GB from system RAM only for a CPU-offloaded one; never mix the two in one comparison.

| Computed total | Verdict |
| --- | --- |
| At or under 85% | Deploy. You have room for spikes and long sessions. |
| 85% to 100% | It will fit today and die during your first burst. Cut context, slots, or precision. |
| Over 100% | Do not deploy. It will not run. |

> [!NOTE]
> The 0.85 is a planning default, not a law. Treat the 15% as a proxy for what you have not measured. Every factor you pin down converts headroom into usable memory; every estimate keeps its share of the reserve. On a dedicated node with a measured runtime (the `nvidia-smi` gap, see [section 5](#5-engine-overhead)) and hard-capped slots and context, running at 0.90 to 0.95 is legitimate. vLLM's default `--gpu-memory-utilization` of 0.9 is exactly this. On a multitasking laptop or a Mac with a low wired-memory limit, 0.80 or lower is the honest number. A fully measured deployment runs near the top; a stack of estimates stays at the default or below.

When you need to cut, go in this order: KV precision first (it halves dynamic memory and barely touches quality), then context cap, then weight precision, then hardware.

---

## 4. The KV cache

Weights are fixed. The KV cache is not. Every token the model has seen leaves behind a Key and Value vector in every layer, so the cache grows with context length and with the number of concurrent users.

$$
\text{KV}_{\text{GB}} = \frac{2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times C \times B_{\text{kv}}}{10^9}
$$

For a batch of \(S\) concurrent sessions, multiply by \(S\).

Two related terms, deliberately distinct. \(\text{KV}_{\text{GB}}\) is what the cache **needs**, computed by this formula. \(\text{KV}_{\text{budget}}\) is what you can **afford** for the cache: the leftover after weights and runtime, \(\text{KV}_{\text{budget}} = 0.85 \times \text{memory} - W_{\text{GB}} - R_{\text{GB}}\). The deployment fits when \(\text{KV}_{\text{GB}} \le \text{KV}_{\text{budget}}\), and [section 4.2](#42-solving-for-context-on-constrained-hardware) solves that equality for context.

| Variable | In `config.json` | Meaning | Tunable? |
| --- | --- | --- | --- |
| \(2\) | - | One Key tensor, one Value tensor, per token, per layer | No |
| \(L\) | `num_hidden_layers` | Number of decoder blocks | No |
| \(n_{\text{kv}}\) | `num_key_value_heads` | Key/Value heads. Read this. It is often 8 where there are 64 attention heads. | No |
| \(d_{\text{head}}\) | `head_dim`, or hidden size divided by heads | Size of one head | No |
| \(C\) | Runtime context limit | Tokens held in memory, prompt plus output | Yes. The main lever. |
| \(B_{\text{kv}}\) | Serving flag | Bytes per cached element: 2 for FP16, 1 for FP8 | Yes. FP8 halves the cache. |
| \(S\) | Serving slot count | Concurrent sessions in VRAM | Yes |

Three cautions. Grouped-Query Attention makes \(n_{\text{kv}}\) a quarter, an eighth, even a sixteenth of the attention-head count. Never assume they match; read `num_key_value_heads` from the config. Do not plan around INT4 KV cache. FP8 is standard in vLLM and TensorRT-LLM; anything below 8 bits is still experimental. And set the context explicitly in your tool. Ollama defaults to a few thousand tokens and LM Studio picks its own; if you never set it, you are running at 4K-8K regardless of what the model supports, and long prompts overflow silently.

### 4.1 Check the config before you download

Every number you need is in the model's `config.json` on Hugging Face. For a plain LLM the values sit at the top level. For a VLM the text values hide under `text_config` and the vision tower under `vision_config`. The vision tower stays in FP16, which is why VLMs carry the higher multiplier in section 2.4.

> [!TIP]
> Gated or private repos need a token: pass `--token` or set `HF_TOKEN` in the environment.

```bash
# Zero-clone, straight from this repo (works once the repo is public; add a git credential for a private one):
uvx --from git+https://github.com/kameshsampath/tensor-tamer.git model-config 'Qwen/Qwen2.5-Coder-7B-Instruct'

# Or clone and run from the project environment:
git clone https://github.com/kameshsampath/tensor-tamer.git && cd tensor-tamer
uv run model-config 'Qwen/Qwen2.5-Coder-7B-Instruct'
```

### 4.2 Solving for context on constrained hardware

When the hardware is fixed, do not pick a context and hope. Invert the formula and solve for the maximum context your leftover memory allows:

$$
C_{\text{max}} = \frac{\text{KV}_{\text{budget}} \times 10^9}{2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times B_{\text{kv}} \times S}
$$

where \(\text{KV}_{\text{budget}} = 0.85 \times \text{memory} - W_{\text{GB}} - R_{\text{GB}}\) (see [section 3](#3-the-budget-rule)).

Worked on the 8 GB laptop from Example A (7B at Q4_K_M, llama.cpp, one user):

1. Budget: \(0.85 \times 8 = 6.8\) GB. Leftover for KV: \(6.8 - 4.68 - 1.0 = 1.12\) GB.
2. \(C_{\text{max}} = \frac{1.12 \times 10^9}{2 \times 28 \times 4 \times 128 \times 2} = \frac{1.12 \times 10^9}{57{,}344} \approx 19{,}500\) tokens.

The card supports about 19K of context. Set 16K at the runtime flag (`-c` in llama.cpp, `--context-length` in `lms load`, the context slider in LM Studio, `--max-model-len` in vLLM). Three rules when the number comes out lower than you need:

- **Cut KV precision before context.** FP8 KV cache halves \(B_{\text{kv}}\) and doubles \(C_{\text{max}}\) on the same card. See [section 9](#9-when-things-go-wrong) for the full order.
- **Know your workload's floor.** Below roughly 8K a coding assistant starts forgetting earlier parts of the file; below 4K, RAG payloads get truncated mid-schema. Context below the floor is a false economy.
- **Set the cap deliberately.** The engine flag is the enforcement. Without it, a long request allocates past your math and the process dies at peak.

---

## 5. Engine overhead

Runtime memory belongs to the engine, and engines differ.

| Engine | Budget | Notes |
| --- | --- | --- |
| llama.cpp / MLX, one user | 0.5 to 1.5 GB | Small buffers, Metal context. |
| vLLM server | 3 to 6 GB per GPU | CUDA graphs, activations, NCCL. `--gpu-memory-utilization` defaults to 0.9: vLLM will not pass 90% of what it sees, and the runtime budget must fit inside that. |
| TensorRT-LLM / NIM | 2 to 5 GB per GPU | Build workspace; CUDA graph toggle helps. |

These are heuristic ranges per engine per GPU, not scalars. The runtime term depends on the engine first, then on GPU count (server budgets are per GPU), then on serving settings (max slots, CUDA graph sizes, max batch) and the model class (VLM and MoE buffers). It does not depend on the CPU or the kind of machine around the GPU. Firm it up with one measurement: start the engine with the model loaded, run one representative request, and read the gap between idle and loaded in `nvidia-smi` (or `powermetrics` on a Mac). That gap is your real \(R_{\text{GB}}\). Once measured, you never need the heuristic again for that setup.

---

## 6. Worked examples

### Example A: 7B on a developer laptop

**Model:** [Qwen/Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
**Target:** 16 GB MacBook Air, Q4\_K\_M, one user, 32K context, FP16 KV cache.

This is the most common private AI starting point: no GPU, no server, just a laptop. We solve the master equation term by term. On a Mac the budget is unified memory; on a PC with a GPU, budget VRAM instead and see the variants below.

**Step 1: read the config.** From the model's `config.json`: \(L = 28\) layers, \(n_{\text{kv}} = 4\) KV heads (GQA), \(d_{\text{head}} = 128\). Note the gap: this model has 28 attention heads but only 4 KV heads. Read `num_key_value_heads`; never guess it.

**Step 2: weights.** Start from the weight formula and substitute. With \(P = 7\), \(b = 4\), and \(m_{\text{quant}} = 1.20\):

$$
W = 7 \times \tfrac{4}{8} \times 1.20 = 4.2\ \text{GB}
$$

The real files are easy to check: the official Q4\_K\_M runs 4.68 GB ([Qwen/Qwen2.5-Coder-7B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF)); the MLX 4-bit runs 4.28 GB ([mlx-community/Qwen2.5-Coder-7B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit)). Use the file size; it is exact (see [section 2.5](#25-file-size-beats-formula)). Each file also reveals its own multiplier, \(m = W_{\text{file}} / (P \times b/8)\): the GGUF gives \(4.68 / 3.8 \approx 1.23\), the MLX gives \(4.28 / 3.8 \approx 1.13\). Both land in the 4-bit band of [section 2.4](#24-the-multiplier-by-format). The MLX number is exact by construction: group size 64 means 4 bits + 16/64 bits = 4.5 bits per weight, and \(7.6\,\text{B} \times \tfrac{4.5}{8} = 4.28\) GB. Q4\_K\_M costs 10% more because it keeps the sensitive tensors at Q6\_K and Q8. Same model, two points on the size-quality curve.

**Step 3: KV cache.** One user, so \(S = 1\). Plugging into the formula:

$$
\text{KV} = \frac{2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times C \times B_{\text{kv}}}{10^9} = \frac{2 \times 28 \times 4 \times 128 \times 32{,}768 \times 2}{10^9} \approx 1.9\ \text{GB}
$$

**Step 4: runtime.** Single-user llama.cpp or MLX: \(R = 1.0\) GB.

**Step 5: sum and check the budget.**

$$
\text{RAM}_{\text{needed}} = 4.7 + 1.9 + 1.0 = 7.6\ \text{GB}
$$

$$
\text{Budget} = 0.85 \times 16 = 13.6\ \text{GB} \quad \Rightarrow \quad 7.6 \le 13.6\ \ \text{fits}
$$

Under half the laptop's memory. The browser, IDE, and Docker you will run alongside it also want RAM. If the machine swaps, generation stalls first.

The levers here are context and model choice. Drop to 8K context and the KV cache falls to half a GB. Want a 14B instead? Weights roughly double to 9 GB and the total lands near 12 GB, which still fits but leaves little for the OS. A 32B at Q4, at roughly 20 GB of weights, does not belong on this machine.

#### Variant: the same 7B on a GPU laptop

Many developer machines have an NVIDIA GPU (say an RTX 4090 Laptop with 24 GB VRAM) instead of a Mac's unified memory. The weights and KV terms are identical; the runtime term is not.

**Step 2: weights.** Same numbers: \(W \approx 4.7\) GB at Q4 (AWQ/GPTQ on the GPU).

**Step 3: KV cache.** Same formula, same config values, so the same 1.9 GB at 32K with FP16 KV.

**Step 4: runtime.** This is where it changes. vLLM is a server engine: CUDA graphs, activation buffers, and NCCL want 3 to 6 GB. Call it \(R = 4\) GB. If you use LM Studio instead, it runs llama.cpp under the hood and the budget stays at the single-user 1 to 1.5 GB.

**Step 5: sum and check.**

$$
\text{VRAM}_{\text{needed}} = 4.7 + 1.9 + 4.0 \approx 10.6\ \text{GB}
$$

$$
\text{Budget} = 0.85 \times 24 = 20.4\ \text{GB} \quad \Rightarrow \quad 10.6 \le 20.4\ \ \text{fits}
$$

Fits either way. The comparison is headroom: the vLLM path uses half the budget but leaves room to raise \(S\) and serve teammates; the LM Studio path is lighter but single-user. Same model, same master equation, different runtime term driving the decision.

#### Variant: the same 7B on an 8 GB GPU (Linux laptop)

The tighter and very common case: a Linux laptop with an RTX 4060/4070 (8 GB VRAM) and 16 GB of system RAM. Same model, same master equation. The budget check now decides *which engine* you can run.

**Step 2: weights.** Unchanged: \(W \approx 4.7\) GB at Q4.

**Step 3: KV cache.** With 8 GB of VRAM, plan for 8K context rather than 32K:

$$
\text{KV} = \frac{2 \times 28 \times 4 \times 128 \times 8{,}192 \times 2}{10^9} \approx 0.5\ \text{GB}
$$

**Step 4: runtime.** This is the decision point. vLLM wants 3 to 6 GB; llama.cpp or Ollama runs in about 1 GB.

**Step 5: sum and check, for each engine.** With vLLM:

$$
\text{VRAM}_{\text{needed}} = 4.7 + 0.5 + 3.5 = 8.7\ \text{GB} \quad > 8\ \text{GB: does not fit}
$$

With LM Studio (llama.cpp), Ollama, or plain llama.cpp:

$$
\text{VRAM}_{\text{needed}} = 4.7 + 0.5 + 1.0 = 6.2\ \text{GB} \quad \le 6.8\ \text{GB budget: fits}
$$

The equation, not preference, picks the engine here. vLLM's runtime term alone exceeds the margin on an 8 GB card, and dropping context to fit would leave a coding assistant that forgets your file. On a Linux desktop, run LM Studio (llama.cpp under the hood, full GPU offload, single user) or Ollama instead.

Two notes for this class of machine. If VRAM runs short, llama.cpp can keep some layers on the CPU-side 16 GB of RAM; the model still runs, at reduced speed. And the OS shares the laptop's 16 GB of RAM with everything else, so treat CPU-offloaded layers as coming out of the same budget that feeds your browser and IDE.

### Example B: 70B on a workstation

**Model:** [meta-llama/Llama-3.1-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct)
**Target:** M4 Max with 128 GB unified memory, Q4\_K\_M via MLX or llama.cpp, one user, 32K context, FP16 KV cache.

**Step 1: read the config.** From `config.json`: \(L = 80\) layers, \(n_{\text{kv}} = 8\) KV heads, \(d_{\text{head}} = 128\).

**Step 2: weights.** The formula, with \(m_{\text{quant}} = 1.20\):

$$
W = P \times \tfrac{b}{8} \times m_{\text{quant}} = 70 \times \tfrac{4}{8} \times 1.20 = 42\ \text{GB}
$$

A real Q4\_K\_M 70B file runs 42.5 GB ([bartowski/Meta-Llama-3.1-70B-Instruct-GGUF](https://huggingface.co/bartowski/Meta-Llama-3.1-70B-Instruct-GGUF)). Use the file size if you have it. It implies \(m = 42.5 / (70 \times 0.5) = 1.21\), inside the Q4\_K\_M row of section 2.4: a big model keeps more tensors in high precision.

**Step 3: KV cache.** One user, \(C = 32{,}768\), \(B_{\text{kv}} = 2\). Substituting into the cache formula:

$$
\text{KV} = \frac{2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times C \times B_{\text{kv}}}{10^9} = \frac{2 \times 80 \times 8 \times 128 \times 32{,}768 \times 2}{10^9} \approx 10.7\ \text{GB}
$$

**Step 4: runtime.** Single-user engine on a workstation: \(R = 1.5\) GB.

**Step 5: sum and check the budget.**

$$
\text{RAM}_{\text{needed}} = 42.5 + 10.7 + 1.5 \approx 54.7\ \text{GB}
$$

$$
\text{Budget} = 0.85 \times 128 = 108.8\ \text{GB} \quad \Rightarrow \quad 54.7 \ll 108.8\ \ \text{fits}
$$

43% of unified memory. Room to spare for longer contexts or more sessions.

> [!WARNING]
> One Mac-specific trap: macOS caps GPU-wired memory below total RAM, by default around 75% on some high-memory machines. A model that fits in 128 GB can still fail if the wired limit is lower. Check `powermetrics` for swap, and raise the limit with `sudo sysctl iogpu.wired_limit_mb` if you need to.

### Example C: 405B on eight H100s

**Model:** [meta-llama/Llama-3.1-405B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-405B-Instruct)
**Target:** 8× NVIDIA H100 SXM 80 GB (640 GB total), FP8 weights, vLLM with tensor parallelism (TP=8), 64 concurrent users at 16K context, FP8 KV cache.

**Step 1: read the config.** The 405B model has \(L = 126\) layers, \(n_{\text{kv}} = 8\) KV heads, \(d_{\text{head}} = 128\). Eight KV heads, not sixteen. Getting this wrong doubles your KV estimate and your hardware bill.

**Step 2: weights.** FP8 means \(b = 8\) and \(m_{\text{quant}} = 1.06\). Substituting into the weight formula:

$$
W = P \times \tfrac{b}{8} \times m_{\text{quant}} = 405 \times \tfrac{8}{8} \times 1.06 \approx 429\ \text{GB}
$$

**Step 3: KV cache.** Per slot, with \(B_{\text{kv}} = 1\) (FP8):

$$
\text{KV}_{\text{slot}} = \frac{2 \times 126 \times 8 \times 128 \times 16{,}384 \times 1}{10^9} \approx 4.2\ \text{GB}
$$

Across \(S = 64\) slots:

$$
\text{KV}_{\text{total}} = 4.2 \times 64 \approx 270\ \text{GB}
$$

**Step 4: runtime.** vLLM server, 3 to 6 GB per GPU across 8 GPUs: \(R \approx 20\) GB for the node.

**Step 5: sum and check the budget.**

$$
\text{VRAM}_{\text{needed}} = 429 + 270 + 20 \approx 720\ \text{GB}
$$

$$
\text{Budget} = 0.85 \times 640 = 544\ \text{GB} \quad \Rightarrow \quad 720 > 640\ \ \text{does not fit}
$$

Over budget by 12.5%, and even a physical fit is not good enough. Each remedy buys a different margin:

| Fix | Effect | New total | Verdict |
| --- | --- | --- | --- |
| Drop to 40 slots | KV falls to 169 GB | 618 GB | Fits the hardware, misses the budget. |
| Drop to 22 slots | KV falls to 93 GB | 542 GB | Meets the budget. |
| Cap context at 12K | KV falls to 203 GB at 64 slots | 652 GB | Not enough alone. |
| Quantize weights to 4-bit | \(W = 405 \times \tfrac{4}{8} \times 1.20 \approx 243\) GB | 281 GB free for KV | Full 64 slots within budget. |
| Two nodes, TP=16 | 1,280 GB available | - | Full 64 slots plus growth room. |

If FP8 weights are a hard requirement, use two nodes. If not, 4-bit weights plus FP8 KV is the best fit on one node.

### Example D: MoE models

**Model:** [deepseek-ai/DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3) (671B total, 37B active)
**Target:** the master equation, with one twist.

Mixture-of-Experts models split the equation in two. Weight memory follows *total* parameters. Speed follows *active* parameters.

**Step 1: read the config.** The MoE twist lives here: the config reports both a total parameter count (all experts) and an active count (experts that fire per token). Use the `text_config` values for \(L\), \(n_{\text{kv}}\), and \(d_{\text{head}}\) as usual; the KV cache formula does not change.

**Step 2: weights, against total parameters.** At 4-bit, substituting the *total* count into the weight formula:

$$
W = P_{\text{total}} \times \tfrac{b}{8} \times m_{\text{quant}} = 671 \times \tfrac{4}{8} \times 1.20 \approx 403\ \text{GB}
$$

Every expert must sit in memory even though only a few fire per token. You cannot size MoE weights by the active count; 37B would suggest 22 GB, and the model would not even load.

**Step 3 and 4: KV cache and runtime.** Same formulas, same `text_config` values. Nothing about the cache changes because the model is sparse.

**Step 5: sum and check.** Add the KV cache and runtime as usual. For DeepSeek-V3 the weights alone are about 403 GB, so with KV and runtime the node total lands near 440 GB. Against one 8×H100 node (640 GB, budget 544 GB) that fits with room for context growth; against a single H100 it obviously does not. And expect the *latency* of a 37B model, because only 37B parameters run per token.

The practical rule: budget for the total, expect the latency of the active.

---

## 7. Speed: memory bandwidth decides tokens per second

Fitting in memory only answers "will it run". Bandwidth answers "how fast". During decoding, every generated token reads the whole model once, so the ceiling is simple:

$$
\text{TPOT}_{\text{max}} \approx \frac{\text{bandwidth}_{\text{GB/s}}}{W_{\text{GB}}}
$$

Real numbers run below this ceiling because the KV cache and activations are read too, and the engine has overhead. Treat it as an upper bound, not a promise. Worked: the 7B at Q4_K_M (4.68 GB of weights) on a base M4 MacBook Air (about 120 GB/s) caps near \(120 / 4.68 \approx 26\) tokens per second; the same file on an H100 SXM (about 3,350 GB/s) caps near 700, before overhead. That is why section 1 says memory decides latency: a model that fits but runs on slow memory is a slow model.

Two consequences. Lowering the quant does double duty: it shrinks the file (fits more) and shrinks the bytes moved per token (faster decode), which is why a Q4 model on a small GPU often feels as fast as a Q8 model on a big one. And CPU offload is a bandwidth cliff, not a gentle slope: PCIe or system RAM runs at tens of GB/s at best, so a spilled layer turns tokens-per-second into a crawl. This is the Apple Silicon swap problem in section 1, and the same reason the 8 GB laptop example in section 6 warns against partial offload.

---

## 8. Context and speculative decoding

Context length is the cheapest thing to waste and the most expensive thing to overbuy. KV memory scales linearly with context, and at very long contexts the cache can outgrow the weights. Two reclaimers matter most. FP8 KV cache halves \(B_{\text{kv}}\). Prefix caching (PagedAttention, on by default in vLLM) stores the shared prefix once instead of per session: a system prompt of \(P\) tokens shared by \(S\) sessions costs \(P\) tokens of cache, not \(S \times P\). At 32K of shared prompt across 64 sessions, that is 2 GB instead of 128 GB. Especially useful for shared system prompts and multi-turn chats.

Speculative decoding pairs a small draft model with the big target model. The memory cost is whatever the draft model itself needs: its weights plus its own KV cache. An 8B draft at Q4 costs about 4.8 GB of weights and half a GB of cache at 32K, roughly 5 GB against a 70B deployment's 55 GB. Run the formulas for your pair rather than applying a percentage.

---

## 9. When things go wrong

| Symptom | What is happening | What to do, in order |
| --- | --- | --- |
| OOM or swap | Weights plus live KV exceed physical memory | FP8 KV cache, cap context, lower weight precision, cut slots, drop the vision tower |
| Slow first token | Prefill is compute-bound; long prompts saturate the cores | Prefix caching, KV reuse across turns, warm workers, trim RAG payloads |
| Slow decoding | Decode is bandwidth-bound | Smaller model, lower precision, speculative decoding, faster GPUs |
| Prompt overflows context | System prompt, tools, and history exceed the limit | Raise context if budget allows, strip unused schemas, window and summarize conversations |

---

## 10. Checklist

1. Check VRAM with `nvidia-smi`, or Mac memory with `powermetrics`. Swap should be zero.
2. Confirm the parameter count and quantization, or better, use the actual file size.
3. Compute KV for the worst case: full context, full slots, at your KV precision.
4. Apply the 85% rule. Cut before you deploy, not after.
5. Read `num_key_value_heads` from the config. Never guess it.
6. On a Mac, check the wired-memory limit, not just total RAM.
7. Watch TTFT and TPOT separately. One says compute, the other says bandwidth.
8. Tune the engine flags: `--gpu-memory-utilization`, CUDA graphs, prefix caching, Metal cache limits.
---

## Appendix A. Reverse lookup: find models that fit your hardware

Everything above solves "given a model, does it fit?". This script solves the reverse: "given my hardware, which models fit?". It searches Hugging Face for GGUF (or MLX) text-generation models, reads each model's `config.json`, computes weights, KV cache, and total with the formulas from this guide, and prints the ones that fit your budget, ranked by size. Repos without a readable `config.json` are excluded on purpose: without `num_hidden_layers`, `num_key_value_heads`, and `head_dim` the KV cache cannot be computed, and a model that will not publish its architecture is not a serious candidate for sizing.

```bash
# Zero-clone, straight from this repo:
uvx --from git+https://github.com/kameshsampath/tensor-tamer.git fit-models --ctx 16384 --search "qwen coder"

# Or clone and run from the project environment:
git clone https://github.com/kameshsampath/tensor-tamer.git && cd tensor-tamer
uv run fit-models --ctx 16384 --slots 1 --runtime 1.0 --library gguf --search "qwen coder"
```

The memory pool is auto-detected (VRAM on a GPU PC via `nvidia-smi`, unified memory on a Mac via `sysctl`); pass `--ram` to override, `--budget-pct` to change the default 0.85, and `--tui` (with the `tui` dependency group) for an interactive slider view. In one paragraph: it queries the Hugging Face API for text-generation models in the chosen library (GGUF or MLX), sorted by downloads with an optional `--search` filter. For each repo it reads `config.json` (unwrapping `text_config` for VLMs, per section 4.1), skips repos without one on purpose, takes the exact quant file size from the repo listing when present (section 2.5) or falls back to $P \times b/8 \times m_{\text{quant}}$ (section 2.4), computes the KV cache with the section 4 formula, and prints a ranked table of $W$, KV, total, and a FITS/over verdict against $0.85 \times$ your memory pool (section 3). Remember `--ram` is the serving pool: VRAM on a GPU PC, unified memory on a Mac. `--library` defaults to `mlx` on macOS and `gguf` elsewhere. For an interactive view of the same table (budget/context knobs re-rank live, pick a model to see its serve command), run `uv run --group tui tensor-tamer tui` and choose "Fit models" — or `fit-models --tui` directly.

> [!NOTE]
> **Units.** Every number here is decimal GB ($10^9$ bytes), matching Hugging Face file sizes. Hardware is sold in binary GiB, so a "24 GB" Mac reports $24 \times 1024^3 = 25.77$ GB of pool — same memory, different unit. Do not "correct" the detected pool by dividing by 1.0737: that is the double-count warning from section 2.4. A second `fit-models` run inside the hour reads cached Hugging Face responses (`--no-cache` or `TENSOR_TAMER_CACHE_TTL=0` bypasses them).


> [!TIP]
> For a polished product instead of a reference script, try [llmfit](https://github.com/AlexsJones/llmfit): it auto-detects your hardware, ships a curated model catalog, picks the best quantization that fits automatically, and estimates tok/s. `fit-models` wins on live Hugging Face search (any model, any `--search`, exact file sizes) and on showing the full budget math per model — a good companion to this guide rather than a competitor. Run both on the same machine with the same budget and diff the shortlists: any disagreement is a case study in curated catalog vs. live file sizes.

---

## 11. Glossary

| Term | Meaning |
| --- | --- |
| Unified memory | Apple Silicon's single pool shared by CPU and GPU. Budget it as one number, and respect the wired-memory cap. |
| VRAM | GPU memory on a discrete card. The pool that matters for GPU deployments; read it with `nvidia-smi`. |
| Weights ($W_{\text{GB}}$) | The model file itself in memory. Fixed once loaded. |
| Quantization | Storing weights in fewer than 16 bits. Smaller file, faster decode, some accuracy cost. |
| Group / block | A set of 32 or 64 weights sharing one FP16 scale (and sometimes zero-point). This metadata is what $m_{\text{quant}}$ prices. |
| $m_{\text{quant}}$ | Multiplier of real over nominal bits per weight. Exact per format where the scheme is uniform; a small range where mixtures vary per model. |
| GGUF | llama.cpp's single-file model format; runs anywhere via llama.cpp, Ollama, LM Studio. |
| MLX | Apple Silicon's model format and framework; `mlx-community` repos, `mlx-lm` or LM Studio. |
| KV cache ($\text{KV}_{\text{GB}}$) | Key/Value vectors stored per token per layer. The dynamic term: grows with context and concurrent users. |
| $\text{KV}_{\text{budget}}$ | Memory you can afford for the KV cache after weights and runtime. Fits when $\text{KV}_{\text{GB}} \le \text{KV}_{\text{budget}}$. |
| GQA (`num_key_value_heads`) | Grouped-Query Attention: fewer KV heads than attention heads, so the cache is smaller than a naive head count suggests. Always read it from `config.json`. |
| Runtime ($R_{\text{GB}}$) | Engine scratch memory: CUDA graphs, activation buffers, scheduler state. Per engine, per GPU. |
| Budget rule | Plan at or under 85% of the memory pool; the 15% covers fragmentation, spikes, and unmeasured error. |
| TPOT | Time per output token, decoding speed. Bounded by memory bandwidth. |
| TTFT | Time to first token, prefill speed. Bounded by compute. |
| Prefix caching / PagedAttention | Storing shared prompt prefixes once instead of per session. |
| Speculative decoding | A small draft model proposes tokens the big model verifies; costs the draft's own weights and KV. |
| MoE | Mixture of Experts: memory follows total parameters, speed follows active parameters. |
| Wired memory limit | macOS cap on how much RAM the GPU may claim, below total RAM on some machines; raise with `sudo sysctl iogpu.wired_limit_mb`. |
