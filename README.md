# qw3

`qw3` is a minimalist, zero-dependency C/Objective-C inference runtime for Apple
Silicon (Metal / Metal 4) supporting **Qwen4-35B-A3B** (`qwen4exp` hybrid MoE +
QSA + PLE), **Inkling 2 Mini** (text + native Metal vision), **Qwen3.6-35B-A3B**
(MoE), and **Qwen3.8-27B** (dense) GGUF models.

Inspired by Salvatore Sanfilippo's DwarfStar/ds4 philosophy, `qw3` focuses on a
small model set, direct Metal kernels, local checkpoints, native agent tooling,
and a self-contained OpenAI-compatible HTTP server (`qw3-server`). Model
weights are not included; `llama.cpp` serves as the reference for GGUF loading
and numerical validation.

## Supported Models

| Model | Validated GGUF | Backend & Highlights |
| :--- | :--- | :--- |
| **Qwen4-35B-A3B** (`qwen4exp` Hybrid DeltaNet/GQA/QSA MoE + PLE) | `Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf`, `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (+ `00002-of-00002.gguf` 10.73 GiB Engram/PLE) | Dynamic VRAM fit + `MTLResidencySet` (40/40 GPU MoE layers on GSQ-RCO; 2-layer Accelerate AMX/NEON CPU-MoE on UD-Q3_K_XL), SSD-streamed PLE with bounded 216 MiB row cache, Metal 4 NAX/MPP prefill (incl. NR1=16/32 MoE tiles & F32/BF16 MPP), fused HC & coalesced `cache64` sigmoid DeltaNet, Split-K/tiled QSA sparse attention (`>2051` tok), native Qwen4 chat/tool template, q8_0 Metal KV cache |
| **Inkling 2 Mini** (26.4B looped MoE) | `Inkling-2-Mini-UD-Q3_K_XL.gguf` | Metal 4 / NAX prefill (4-bucket direct-tensor MoE, batch 1024 default), zero-sync GPU-indexed MoE decode, FP16 KV, zero env vars |
| **Inkling 2 Mini Vision** (`inkling2v`) | `mmproj-Inkling-2-Mini-F16.gguf` | Native Metal ViT (`metal/qw3_vision.metal`) + `ImageIO`/`CoreGraphics`, 2D RoPE, `simdgroup_matrix` FlashAttention, LRU cache |
| **Qwen3.6 35B-A3B** (Hybrid DeltaNet/GQA MoE) | `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` | Full Metal offload, FP16 KV, ~633 tok/s warmed `pp4096` prefill |
| **Qwen3.8 27B** (Hybrid DeltaNet/GQA dense) | `Qwen3.8-27B-UD-Q3_K_XL.gguf`, `UD-IQ3_XXS` | Full Metal offload (`--ngl 64`), partial-tile staged Metal 4 FFN/GQA prefill, packed8 DeltaNet |

All measurements and tests were run on a fanless **MacBook Air M5 (24 GB
unified memory)** up to **32,768 tokens**. The Qwen4 agent/server scripts now default
to **65,536-token** context with q8_0 KV cache (see Quick Start). Other quantizations
and hardware configurations should be treated as unvalidated until tested.

## Build

Requires macOS with Xcode Command Line Tools and Python 3:

```sh
make metal      # qw3-cli, qw3-agent, qw3-server (+ vision), qw3-bench, qw3-eval
make cpu        # CPU-only builds (*-cpu)
make voice-setup # Optional local voice mode (see docs/voice.md)
```

## Quick Start

### Qwen4-35B-A3B (`UD-Q3_K_XL`, Split GGUF + CPU-Only Engram/PLE)

Place both split shards (`Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf` and
`00002-of-00002.gguf`) in `../../models/`. Shard 2 (10.73 GiB Engram/PLE table)
is automatically `mmap`-ed CPU-only and never wired into GPU VRAM.

```sh
# Single-turn CLI (FP16 KV shown; add --kv-q8 to halve GQA KV RAM; QSA sparse attention beyond 2,051 tokens)
./qw3-cli --metal --kv-f16 -m ../../models/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
  --ctx 32768 --nothink -n 128 -p "Reply with OK."

# Interactive coding agent (64K context, q8_0 KV, native Qwen4 reasoning effort & native tool calls)
./start-qwen4-agent.sh             # thinking on (default)
./start-qwen4-agent.sh --nothink   # direct replies

# OpenAI-compatible HTTP server (port 8080, 64K context, q8_0 KV, no aux slot)
./start-qwen4-server.sh
```

### Qwen4-35B-A3B GSQ-RCO-IQ3_XXS

Put both GGUF shards in `../../models/` and run `make metal` after updating.
Use `./start-qwen4-gsq-agent.sh` or `./start-qwen4-gsq-server.sh` for the
128K context preset with Q8 KV. Set `MODEL` to override the first shard path.

Metal 4 prefill selects 16-token expert tiles for batches of 8–128 tokens
when both projections support them. Larger batches keep 32-token tiles.
Set `QW3_Q4_MOE_N16_DISABLE=1` to force the previous tile selection.
Starting at 128 tokens, eligible BF16 projections use MPP with half-precision
weights and FP32 accumulation. Rounding can affect logits and generated text.
Set `QW3_Q4_BF16_MPP_DISABLE=1` to restore the previous BF16 row reductions.
Both switches leave single-token decode unchanged.

### Inkling 2 Mini (Zero Environment Variables)

```sh
# Single-turn CLI
./qw3-cli --metal -m ../../models/Inkling-2-Mini-UD-Q3_K_XL.gguf \
  --ctx 32768 --nothink --temp 0 -n 128 -p "Reply with OK."

# Interactive coding agent (32K context)
./start-inkling-agent.sh

# OpenAI-compatible HTTP server (+ automatic --mmproj vision if present)
./start-inkling-server.sh
```

### Qwen3.6 / Qwen3.8

```sh
# Qwen3.6 MoE CLI & Agent
./qw3-cli -m ../../models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --ctx 16000 --nothink -p "hello"
./qw3-agent -m ../../models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --ctx 16000 --nothink

# Qwen3.8 Dense CLI, Agent & Server
./qw3-cli -m ../../models/Qwen3.8-27B-UD-Q3_K_XL.gguf --ngl 64 --ctx 2048 --nothink -p "ciao"
./qw3-agent -m ../../models/Qwen3.8-27B-UD-Q3_K_XL.gguf --ngl 64 --kv-f16 --ctx 2048 --compact-tools --nothink
./start_qwen38_server.sh
```

## OpenAI API Server & Vision (`qw3-server`)

`qw3-server` is a zero-dependency C99 POSIX-socket HTTP/1.1 server built
directly on `qw3.h`, inheriting all Metal 4 / NAX optimizations.

- **Endpoints**: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, `POST /tokenize`, CORS `OPTIONS`, optional `--api-key KEY`.
- **Chat & Tools**: SSE streaming (`stream: true`, `stream_options.include_usage`), `timings`, `reasoning_content` split (`reasoning_effort` / `enable_thinking`), OpenAI `tools` / `tool_calls`, `stop` sequences, client disconnect cancellation, and multi-turn KV prefix reuse. For Qwen4, chats are encoded with native control tokens: the system block carries the reasoning-effort line plus the `<tool_call>` / `<function=...>` spec, and assistant history re-renders `reasoning_content` and `tool_calls` as `<function>` / `<parameter>` blocks wrapped in `<tool_call>` tokens. Streamed Qwen4 tool calls are parsed into OpenAI `tool_calls` deltas (JSON-typed parameters) with `finish_reason="tool_calls"`; `reasoning_effort` is accepted via `chat_template_kwargs`, `thinking.type` (enabled/disabled), and the `xhigh` alias.
- **Native Metal Vision (`--mmproj`)**: supports `inkling2v` (`F16`, `BF16`, `F32`) with native `ImageIO` decoding (PNG, JPEG, WebP, GIF, HEIC, BMP, TIFF) via `image_url` (`data:image/...;base64,...` or `file://...`). Single command buffer for all 23 ViT layers + projector (`cosine = 0.9999996` vs FP32 CPU). Encoded images are LRU-cached (8 slots) and bound to content-hashed negative sentinels in the session timeline, skipping both ViT encoding (`0 ms`) and visual prefill on follow-up turns.
- **Memory footprint (M5 24 GB, `--ctx 32768`)**: `mmproj-F16` is zero-copy `mmap`-backed (~610 MiB); a `1280×720` image adds ~201 MiB of GPU scratch (`~1.53 GiB` total `phys_footprint` for KV + scratch, 0 swap). Bound max visual tokens with `--vision-max-tokens N` (default `4096`).

```sh
./qw3-server --metal --ctx 32768 --port 8080 \
  -m ../../models/Inkling-2-Mini-UD-Q3_K_XL.gguf \
  --mmproj ../../models/mmproj-Inkling-2-Mini-F16.gguf

# Multimodal OpenAI request
B64=$(base64 -i image.png | tr -d '\n')
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"inkling\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$B64\"}},{\"type\":\"text\",\"text\":\"Describe this image concisely.\"}]}]}"
```

## Performance (Apple M5 Air, 24 GB)

### Qwen4-35B-A3B (`Qwen4-35B-A3B-UD-Q3_K_XL`, FP16 KV)

> Note: these numbers were measured with FP16 KV. The shipped agent/server scripts
> now default to `--kv-q8 --ctx 65536` (q8_0 KV halves GQA KV RAM); treat them as
> indicative, not re-measured.

Measured December 5, 2026 with default settings (auto VRAM fit: `16.49 GiB` GPU
with `MTLResidencySet`, 2 MoE layers on CPU via Accelerate AMX + NEON, 10.73 GiB
PLE shard CPU-only `mmap`, 0 OOM, 0 swapouts) vs `llama.cpp` (`b12992` / `v1.1.1`):

| Workload | `qw3` Metal 4 | `llama.cpp` b12992 | Delta |
| :--- | ---: | ---: | ---: |
| Prefill `pp512`, depth 0 (`ctx=4096`) | **707.73 tok/s** | 458.26 tok/s | **+54.4%** |
| Decode `tg64`, depth 0 (`ctx=4096`) | **35.37 tok/s** | 31.13 tok/s | **+13.6%** |
| Prefill `pp512`, depth 2,048 (QSA sparse) | **589.03 tok/s** | — | 2.41× vs naive QSA |
| Decode `tg64`, depth 2,048 (QSA sparse) | **33.78 tok/s** | — | 2.19× vs naive QSA |
| Decode `tg64`, depth 0 (`ctx=32768`, 704 MiB KV+DN) | **32.13 tok/s** | — | 0 OOM, 0 swap |

End-to-end verification on M5 24 GB: 2,271-token QSA needle retrieval (`HYPERION-42`)
at **611.1 tok/s** prefill / **29.2 tok/s** decode, and `start-qwen4-agent.sh --ctx 32768`
tool-calling turns at **486–546 tok/s** prefill (0 swapouts).

### Qwen4-35B-A3B (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`)

Measured December 11, 2026 with `qw3-bench --metal --llama-style -r 3` (auto VRAM
fit: `13.06 GiB` GPU weights with `MTLResidencySet`, **40/40 MoE layers on GPU**,
`0` CPU-MoE layers, 10.73 GiB PLE shard streamed from SSD with 216 MiB row cache,
0 OOM, 0 swapouts):

| Workload | `qw3` Metal 4 | vs `UD-Q3_K_XL` |
| :--- | ---: | ---: |
| Prefill `pp128`, depth 0 (`ctx=4096`, FP16 KV) | **540.11 tok/s** | — |
| Prefill `pp512`, depth 0 (`ctx=4096`, FP16 KV) | **774.60 tok/s** | **+9.4%** |
| Decode `tg64`, depth 0 (`ctx=4096`, FP16 KV) | **41.39 tok/s** | **+17.0%** |
| Prefill `pp512`, depth 2,048 (QSA sparse, FP16 KV) | **675.94 tok/s** | **+14.8%** |
| Decode `tg64`, depth 2,048 (QSA sparse, FP16 KV) | **38.41 tok/s** | **+13.7%** |
| Prefill `pp512`, depth 0 (`ctx=131072`, `--kv-q8`, 1,420 MiB KV+DN) | **647.03 tok/s** | 0 CPU-MoE, 0 OOM |
| Decode `tg64`, depth 0 (`ctx=131072`, `--kv-q8`, 1,420 MiB KV+DN) | **40.62 tok/s** | 0 CPU-MoE, 0 OOM |

### Inkling 2 Mini (`Inkling-2-Mini-UD-Q3_K_XL.gguf`, FP16 KV)

Measured November 23, 2026 with default settings (zero environment variables, batch 1024 default) vs `llama.cpp` (`b12588-mix-c0c3de8`):

| Workload | `qw3` Metal 4 | `llama.cpp` b12588 | Delta |
| :--- | ---: | ---: | ---: |
| Prefill `pp128`, depth 0 | **436.06 tok/s** | 198.77 tok/s | **+119.4% (2.19×)** |
| Prefill `pp512`, depth 0 | **682.48 tok/s** | 216.55 tok/s | **+215.2% (3.15×)** |
| Prefill `pp1024`, depth 0 | **708.23 tok/s** | — | — |
| Decode `tg32`, depth 0 | **28.60 tok/s** | 19.78 tok/s | **+44.6%** |
| Decode `tg32`, depth 1,024 | **25.63 tok/s** | 18.95 tok/s | **+35.3%** |

`qw3-agent --ctx 32768` also passes tool-call, resume, and 20,234-token needle
tests (1,324.5 MiB peak private footprint, 0 swap; ~522.7 tok/s cold prefill on
the 1,824-token agent system+prompt turn).

### Qwen3.8 27B (`Qwen3.8-27B-UD-IQ3_XXS.gguf`, FP16 KV)

Measured November 23, 2026 with default settings (partial-tile `staged128` enabled for all `n_tokens >= 64`):

| Workload | `qw3` Metal 4 | Notes |
| :--- | ---: | :--- |
| Prefill `pp128`, depth 0 | **170.6 tok/s** | +1.4% vs `llama.cpp` b11960 |
| Prefill `pp512`, depth 0 | **171.6 tok/s** | +14.5% vs `llama.cpp` b11960 |
| Agent prefill (`1,831` tokens, non-128-multiple) | **163.0 tok/s** | `qw3-agent --no-prefix-cache` |
| Decode `tg32`, depth 0 | **10.42 tok/s** | — |
| Decode `tg32`, depth 1,024 | **10.25 tok/s** | — |

### Qwen3.6 35B-A3B (`UD-IQ4_XS`, FP16 KV)

| Workload | Context | Result |
| :--- | ---: | ---: |
| Prefill `pp4096`, warmed (`r=3`) | 16,000 | 633.49 tok/s |
| Decode `tg128`, depth 4,096 (`r=3`) | 16,000 | 39.08 tok/s |
| Decode `tg128`, depth 16,384 | 17,000 | 32.84 tok/s |

## Local Agent (`qw3-agent`)

- **Native tools**: `read`, `more`, `list`, `write`, `edit`, `search`, `bash`, `search_web`, `visit_url`, plus optional `get_skeleton` / `get_function` (`codenav`) and `semantic_search` (`colgrep`).
- **Session persistence**: atomic Metal KV/state checkpoints with strict SHA-256 build/kernel fingerprinting (automatic fallback to transcript replay on mismatch) and reusable system+tool prefix caches (`--no-prefix-cache` to disable).
- **Context management**: interruptible prefill (`/interrupt`), automatic tool-output spilling, and context compaction (`/compact`).
- **Commands**: `/help`, `/status`, `/tools on|off`, `/think`, `/nothink`, `/chdir`, `/compact`, `/save`, `/list`, `/switch`, `/del`, `/quit`.

## Validation

```sh
make test-runtime-fingerprint  # Metal source/flag build fingerprint check
make test-inkling-metal        # Inkling logits vs llama.cpp + rewind replay
make test-inkling-window       # Inkling sliding-window ring wrap
make test-server               # 9-part OpenAI API suite (SSE, tools, KV reuse)
python3 tests/test_server_qwen4.py    # Qwen4 native tool-call streaming suite (tool turn + follow-up result)
python3 tests/test_qwen4_gsq_prefill.py  # GSQ Metal logits vs previous paths (override with QW3_GSQ_MODEL)
make test-server-vision        # 5-part Inkling vision suite (PNG, OCR, JPEG, KV reuse)
make test-regression           # Core Qwen3 Metal regression suite
```

## Documentation

Detailed design notes, kernel maps, and historical M5 experiment records live
in `docs/`:

- [Inkling 2 Mini architecture & roadmap](docs/inkling-2-mini.md)
- [Metal kernel layout & overrides](docs/metal_kernels.md)
- [Metal prefill validation & benchmark history](docs/metal_prefill_validation.md)
- [Local voice mode setup](docs/voice.md)

## License

MIT License. See `LICENSE` and `THIRD_PARTY_NOTICES.md`.
