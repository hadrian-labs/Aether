<p align="center">
  <img src="docs/assets/hadrian-labs-banner.png" alt="Hadrian Labs" width="100%">
</p>

# Aether

[![Build & Release (CUDA 13.3)](https://github.com/hadrian-labs/aether/actions/workflows/release.yml/badge.svg)](https://github.com/hadrian-labs/aether/actions/workflows/release.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A Blackwell-native (`sm_120` / `sm_121`) local inference engine for large Mixture-of-Experts models on consumer NVIDIA GPUs, maintained by [Hadrian Labs](https://github.com/hadrian-labs).

Aether pairs native Blackwell tensor-core execution with mixed-precision per-expert MoE kernels, fused register-level Block-16 Hadamard transforms, optional per-head Q/K channel scaling, multi-GPU peer offloading with elastic KV growth, and a built-in Web Console plus OpenAI/Anthropic-compatible API server via `aether serve`.

> **Blackwell-only (`sm_120` / `sm_121`):** Aether targets NVIDIA RTX 50-series and RTX PRO Blackwell GPUs (older architectures such as RTX 40-series are rejected at configure time). For universal `llama.cpp` / Ollama / LM Studio inference on any GPU, see [`Hadrian-Qwen4-35B-A3B-Compact-IQ4` (GGUF)](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Hadrian-Compact-IQ4-GGUF).

---

## Key Capabilities

- **Mixed Per-Expert `NVFP4 + MXFP8` (`v8`) Kernels (1-GPU & Multi-GPU Peer):** Device-side sub-plan splitting executes `NVFP4` and `MXFP8` experts natively on Blackwell tensor cores across both prefill (`W4A8` MMQ + `FP4`/`MXFP8` flat prefill) and decode, including multi-GPU peer offloading.
- **Online Block-16 Walsh-Hadamard Transform:** Pure-register normalized `H_16 / 4` activation transform fused directly into NVFP4 prefill, decode tile, and peer kernels with zero extra global memory round-trips.
- **Per-Head Q/K Channel Scaling (`KVC1`):** Optional `kv_scales` pack section applies reciprocal post-RoPE scaling to `Q` and `K` across 1-GPU, peer, and layer-split modes.
- **Balanced 2-GPU Peer Striping & Elastic KV:** Slot-exact per-layer MoE striping, two-GPU `int8` bit-plane vocabulary screening for equal- or lower-bandwidth peer cards, and verified mixed-`v8` elastic KV growth out to `128K+` context.
- **CUDA 13.2 `IQ{1..3}_S` Safety Fix:** Explicit shift-and-mask byte extraction (`packed_byte`) avoids the CUDA 13.2 `cicc` miscompilation bug on `IQ{1..3}_S` kernels for users compiling on CUDA 13.2.
- **Self-Contained Serving & Web Console:** Single OpenAI & Anthropic API server (`aether serve`) with zero-CLI local `.aether` folder discovery, live pre-load VRAM fit estimation, guided load settings, Chat Studio (vision/code drop, saved history, Markdown export, sampling presets), one-click Claude Code / Cursor / Python connect snippets, and real-time VRAM/slot/TPS telemetry.

---

## Measured Performance (`Aether v1.0.0`)

<p align="center">
  <img src="docs/assets/benchmark-throughput.png" alt="Aether v1.0.0 Decode Throughput and Cold Prefill Context Scaling on Consumer 16 GB Blackwell GPUs" width="100%">
</p>

Measured on **Qwen4-35B-A3B** ([`Qwen4-35B-A3B.aether`](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Aether), `32.81 GiB` incl. embedded BF16 vision; measured on bit-identical text/expert weights prior to appending the vision tower) via [`hadrian-labs/evals`](https://github.com/hadrian-labs/evals) (`eval.py speed` + `eval.py run`, `temperature=0`, `seed=42`, `thinking=off`, `INT8` KV, `dflash2` speculative drafter, `--ple-io ram`, verified `0%` cached cold prefill):

### Standardized Decode & Cold-Prefill Scaling (RTX 5060 Ti 16 GB)

| Setup | Conv TG | Code TG | JSON TG | Prose TG | 2K Cold PP | 8K Cold PP | 16K Cold PP | 32K Cold PP | 64K Cold PP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1x 16 GB** (`PCIe Gen 5 x8`) | `145.3 tok/s` | `196.5 tok/s` | **`264.4 tok/s`** | **`119.0 tok/s`** | **`5,336 tok/s`** (`0.38s`) | **`8,147 tok/s`** (`1.02s`) | **`8,190 tok/s`** (`2.05s`) | **`7,231 tok/s`** (`4.67s`) | `7,312 tok/s` (`9.23s`) |
| **2x 16 GB Peer** (`100%` VRAM) | **`189.9 tok/s`** | **`201.2 tok/s`** | `212.4 tok/s` | `102.4 tok/s` | `4,263 tok/s` (`0.47s`) | `6,743 tok/s` (`1.24s`) | `7,224 tok/s` (`2.33s`) | `7,178 tok/s` (`4.69s`) | **`7,808 tok/s`** (`8.64s`) |

### Long-Context & Reliability Verification (`v1.0.0`, `2x 16 GB Peer`)

- **NIAH Multi-Needle (`4K` to `128K` / `134,220` actual tokens, `INT8` KV):** **`100.0%`** (`45/45` needles across `15/15` trials; `128K` cold prefill at **`7,355 tok/s`** and decode at **`216.1 tok/s`**).
- **Coding, Instruction Following & Tool Use (`1,138` consecutive requests, `0` errors):** **`85.98%`** HumanEval+ (`363.8 tok/s` med), **`76.19%`** MBPP+ (`277.6 tok/s` med), **`78.19%`** prompt-strict / **`82.62%`** prompt-loose IFEval (`n=541`), and **`92.50%`** (`37/40`) JSON Schema & OpenAI Tool-Calling.
- **Full Model Quality Benchmarks & Raw Ledger:** See the [`Qwen4-35B-A3B-Aether`](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Aether) model card and `eval_results.json`.
- **Blackwell Kernel Roofline & Hardware SASS Counters:** See [docs/kernel-benchmarks.md](docs/kernel-benchmarks.md) (reproducible via `aether-kernel-bench`: `91.5%` GDDR7 peak decode, `90.5%` peak / `+1.1%` delta with fused `H_16 / 4`, `85.5%` peak mixed-`v8` CUDA Graph + PDL, `0` register spill).

---

## Requirements

- **GPU:** NVIDIA Blackwell (`sm_120` RTX 50-series / RTX PRO Blackwell, or `sm_121`)
- **CUDA Toolkit:** `13.0` or newer (**`13.3+` recommended**)
- **Compiler:** Visual Studio 2022+ Build Tools (Windows) or GCC 12+ / Clang 17+ (Linux), CMake `3.24+`, Ninja
- **Python:** **`3.12+`** (recommended inside a local `.venv`, which `bin/aether serve` detects automatically)
- **Host RAM:** `32 GB` minimum for 35B MoE models on 16 GB GPUs (default NVMe `--ple-io direct`); `48-64 GB+` if using `--ple-io ram`

---

## Prebuilt Releases (Recommended)

Prebuilt **Windows x64** and **Linux x86_64** archives compiled with **CUDA 13.3** (`qwen4exp;inkling2;deepseek41`, `sm_120`) are published on the [Releases page](https://github.com/hadrian-labs/aether/releases) with `SHA256SUMS.txt`.

1. Extract the release archive and keep `bin/aether` (or `bin\aether.exe`) inside the extracted folder.
2. Create a local Python 3.12+ virtual environment inside that folder:
   - **Windows:** `python -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`
   - **Linux:** `python3 -m venv .venv` then `.venv/bin/pip install -r requirements.txt`
3. Make sure CUDA 13.x cuBLAS (`cublas64_13.dll` on Windows / `libcublas.so.13` on Linux) is available via your CUDA Toolkit 13.x `PATH` / `LD_LIBRARY_PATH` (or `pip install nvidia-cublas`).

---

## Building from Source

### Windows (CUDA 13.x + Ninja)

```cmd
git clone https://github.com/hadrian-labs/aether.git
cd aether
build.bat
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

This builds `bin\aether.exe` (default models: `qwen4exp;inkling2;deepseek41`; override via `set AETHER_MODELS=...` before running `build.bat`). Ensure your CUDA `bin\x64` folder is on `PATH` when running `bin\aether.exe`.

### Linux

```bash
git clone https://github.com/hadrian-labs/aether.git
cd aether
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DAETHER_MODELS="qwen4exp;inkling2;deepseek41" \
  -DBUILD_TESTING=OFF
cmake --build build --target aether -j
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The built binary is written to `bin/aether`.

> **Keep `bin/aether` inside the repo directory:** `aether serve` resolves `serve/`, `docs/`, and `data/profiles/` relative to the parent directory of `bin/`. Do not copy the binary standalone to `/usr/local/bin` or `C:\Windows`.

---

## Quick Start

### Published `.aether` Models (Prebuilt Out of the Box)

- **Qwen4-35B-A3B (Full 4-Bit, 32 GB / 2x 16 GB Peer):** [`HadrianLabs/Qwen4-35B-A3B-Aether`](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Aether) (`32.81 GiB`, mixed `NVFP4 + MXFP8` + fused Block-16 Hadamard + embedded BF16 vision + `dflash2`).
- **Qwen4-35B-A3B (Single-16 GB Zero-Spill):** [`HadrianLabs/Qwen4-35B-A3B-Single-GPU-Aether`](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Single-GPU-Aether) (`27.38 GiB`, `STQ-PAIR1 v8` Trellis, `100%` VRAM on one 16 GB card + embedded BF16 vision + `dflash2`).
- **Inkling-2-Mini (NVFP4 & Compact):** [`HadrianLabs/Inkling-2-Mini-Hadrian-Aether`](https://huggingface.co/HadrianLabs/Inkling-2-Mini-Hadrian-Aether) (`NVFP4` & `Compact` packs with vision + `dflash2`).
- **DeepSeek-V4.1 (`deepseek41`):** Adapter precompiled in all release binaries (`v8` per-expert EXL3/STQ-PAIR1, `NVFP4`, `IQ1-IQ3`/`MXFP4`, Engram, vision, and `dspark`).

### 1. Download a Model

```bash
# Qwen4-35B-A3B (Full 4-bit)
hf download HadrianLabs/Qwen4-35B-A3B-Aether \
  Qwen4-35B-A3B.aether --local-dir .

# Or Qwen4-35B-A3B (Single-16 GB zero-spill)
hf download HadrianLabs/Qwen4-35B-A3B-Single-GPU-Aether \
  Qwen4-35B-A3B-Single-GPU.aether --local-dir .

# Or Inkling-2-Mini (NVFP4 or Compact)
hf download HadrianLabs/Inkling-2-Mini-Hadrian-Aether \
  Hadrian-Inkling-2-Mini-NVFP4.aether --local-dir .
```

### 2. Launch the Server

*(On Windows, replace `./bin/aether` with `.\bin\aether.exe` and `\` line continuations with `^` in Command Prompt or `` ` `` in PowerShell.)*

#### Zero-CLI Web Console & Model Library (Easiest)

Start Aether with no `--model` flag (or point it at a folder of `.aether` packs) to discover models, check live VRAM fit on your GPUs, tweak context/KV/drafter settings, and load or swap packs straight from the browser:

```bash
./bin/aether serve --port 8090 --open
# Or pre-register a folder of .aether packs:
./bin/aether serve ./my-models --port 8090 --open
```

#### Single 16 GB Blackwell GPU (Zero-Spill `Qwen4-35B-A3B-Single-GPU.aether`, `100%` VRAM)

```bash
./bin/aether serve Qwen4-35B-A3B-Single-GPU.aether \
  --alias Qwen4-35B-A3B-Single-GPU \
  --gpu 0 \
  --drafter dflash2 \
  --kv int8 \
  --spec 12 \
  --max-context 65536 \
  --ple-io direct \
  --prefill-cpu-share 0.2 \
  --max-running 1 \
  --vram-reserve-mib 256 \
  --resident-experts \
  --vision dynamic \
  --host 127.0.0.1 --port 8090
```

#### Single 16 GB Blackwell GPU (Full 4-Bit `Qwen4-35B-A3B.aether`, `32 GB+` RAM safe)

```bash
./bin/aether serve Qwen4-35B-A3B.aether \
  --alias Qwen4-35B-A3B \
  --gpu 0 \
  --drafter dflash2 \
  --kv int8 \
  --max-context 32768 \
  --vram-reserve-mib 256 \
  --prefill-cpu-share 0.2 \
  --vision dynamic \
  --host 127.0.0.1 --port 8090
```

> **48-64 GB+ RAM speed tip:** Add `--ple-io ram` to lock the `10.73 GiB` N-gram/Engram table in host RAM instead of streaming from NVMe (`--ple-io direct`, the default).

#### Single 32 GB Blackwell GPU (e.g., RTX 5090, `100%` VRAM)

```bash
./bin/aether serve Qwen4-35B-A3B.aether \
  --alias Qwen4-35B-A3B \
  --gpu 0 \
  --drafter dflash2 \
  --kv int8 \
  --max-context 131072 \
  --vram-reserve-mib 512 \
  --spec 12 \
  --vision dynamic \
  --host 127.0.0.1 --port 8090
```

#### Dual 16 GB Blackwell GPUs (Peer Mode, `100%` VRAM Expert Residency)

```bash
./bin/aether serve Qwen4-35B-A3B.aether \
  --alias Qwen4-35B-A3B \
  --gpu 0,1 --gpu-mode peer \
  --drafter dflash2 \
  --kv int8 \
  --max-context 131072 \
  --vram-reserve-mib 256 \
  --peer-reserve-mib 768 \
  --spec 12 \
  --vision dynamic \
  --host 127.0.0.1 --port 8090
```

### 3. Smoke Test

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"What is 35 * 46?"}],"temperature":0,"max_tokens":64}'
```

Once running, Aether exposes:
- **Web Console & Live Telemetry:** `http://127.0.0.1:8090/`
- **OpenAI API:** `http://127.0.0.1:8090/v1/chat/completions`
- **Anthropic API:** `http://127.0.0.1:8090/v1/messages`

### Key Tuning Flags

- `--vram-reserve-mib N` / `--peer-reserve-mib N`: VRAM kept free for CUDA graphs, scratch buffers, and desktop display overhead (increase to `512` or `1024` if that GPU drives a monitor).
- `--prefill-cpu-share 0.2`: Keeps `80%` of streamed prompt experts on Blackwell tensor cores rather than CPU.
- `--spec 12`: Enables up to 12-token DFlash2 speculative verify windows when experts fit in VRAM (`0` disables speculation).
- `--vision dynamic`: Loads an embedded BF16 vision tower (`vision/mmproj`) into pinned host RAM (`0 GiB` standing vision weights in VRAM) and transiently borrows expert-cache slots only while encoding an image. Drop the flag for text-only startup.

---

## License & Attributions

Aether is open-source under the **MIT License**. Portions of the core runtime incorporate MIT-licensed upstream and third-party components (**MIT**, **Apache License 2.0**, and **SIL Open Font License 1.1**); full copyright notices and attributions are preserved in [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
