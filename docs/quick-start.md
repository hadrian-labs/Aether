# Aether Quick Start

Aether is a local inference engine for NVIDIA Blackwell (`sm_120` / `sm_121`) GPUs, supporting native `.aether` model packs with OpenAI- and Anthropic-compatible APIs and a built-in web console.

## Hardware Requirements

- **GPU:** NVIDIA Blackwell (`sm_120` RTX 50-series / RTX PRO Blackwell, or `sm_121`). Older architectures (RTX 40-series and earlier) are not supported.
- **CUDA:** CUDA Toolkit 13.0+ (CUDA 13.3+ recommended).
- **Python:** Python 3.12+ (recommended inside a local `.venv`, which `bin/aether serve` detects automatically).
- **Host RAM:** 32 GB minimum for 35B MoE models on 16 GB GPUs (with default NVMe `--ple-io direct`); 48–64 GB+ recommended if using `--ple-io ram`.

## Running Aether

Always run `bin/aether` (or `bin\aether.exe`) from its repository checkout so it can locate `serve/` and `data/profiles/`.

### Single 16 GB GPU (e.g., RTX 5060 Ti 16 GB)

```bash
./bin/aether serve Hadrian-Qwen4-35B-A3B-Blackwell-V2.aether \
  --gpu 0 --kv int8 --max-context 65536 \
  --vram-reserve-mib 256 --prefill-cpu-share 0.2 \
  --host 127.0.0.1 --port 8090
```

On machines with **48–64 GB+ RAM**, add `--ple-io ram` to lock the per-layer N-gram table in RAM for faster decode. On **32 GB RAM**, keep the default `--ple-io direct` (NVMe streaming).

### Single 32 GB GPU (e.g., RTX 5090 — 100% VRAM)

```bash
./bin/aether serve Hadrian-Qwen4-35B-A3B-Blackwell-V2.aether \
  --gpu 0 --kv int8 --max-context 131072 \
  --vram-reserve-mib 512 --spec 12 \
  --host 127.0.0.1 --port 8090
```

### Dual 16 GB GPUs (Peer Mode — 100% VRAM Expert Residency)

```bash
./bin/aether serve Hadrian-Qwen4-35B-A3B-Blackwell-V2.aether \
  --gpu 0,1 --gpu-mode peer --kv int8 --max-context 131072 \
  --spec 12 --vram-reserve-mib 256 --peer-reserve-mib 768 \
  --host 127.0.0.1 --port 8090
```

## API Endpoints

- **Web Console:** `http://127.0.0.1:8090/`
- **OpenAI Chat Completions:** `POST http://127.0.0.1:8090/v1/chat/completions`
- **Anthropic Messages:** `POST http://127.0.0.1:8090/v1/messages`
- **Health & Models:** `GET /health`, `GET /v1/models`, `GET /v1/status`
