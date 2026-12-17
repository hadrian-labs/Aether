# Aether Configuration & Engine Flags

## GPU Selection & Multi-GPU Modes

- `--gpu 0` — Run on a single GPU (default).
- `--gpu 0,1 --gpu-mode peer` — Primary GPU runs the main stack while the peer GPU holds additional resident experts and assists decode/vocabulary screening. Best mode for dual 16 GB cards running 35B MoE models.
- `--gpu 0,1 --gpu-mode split` — Divides transformer layers across multiple GPUs.
- `--vram-reserve-mib N` — VRAM reserved on the primary GPU for CUDA graphs, scratch buffers, and display overhead (default varies; `256`–`512` is typical on desktop GPUs).
- `--peer-reserve-mib N` — VRAM reserved on peer GPUs (default `600`; raise to `768`–`1024` if the peer card drives a display).

## Memory & N-gram / PLE I/O

- `--ple-io direct` *(default)* — Streams per-layer embedding / N-gram rows directly from NVMe with ~0 GiB RAM overhead. Recommended on 32 GB RAM desktops.
- `--ple-io ram` — Locks the full N-gram table (~10.7 GiB for Qwen4-35B-A3B) in RAM for lower decode latency. Requires 48–64 GB+ host RAM when combined with CPU-resident MoE experts.
- `--resident-experts` *(default)* — Keeps non-VRAM MoE experts in RAM (page-locked where available) instead of re-reading from disk.
- `--prefill-cpu-share F` — Fraction (`0.0`–`1.0`) of streamed prompt experts computed on CPU during batched prefill. Lower values (e.g., `0.2`) shift more work to Blackwell's W4A8 tensor cores.

## KV Cache & Speculative Decoding

- `--kv fp16|int8|nvfp4|q4_0|k8v4` — Selects KV cache precision (`int8` halves VRAM vs `fp16` with negligible quality impact).
- `--max-context N` — Maximum KV cache length (e.g., `65536`, `131072`, `262144`).
- `--spec N` — Maximum speculative verify window length (e.g., `12` with DFlash2 when experts fit in VRAM; `0` disables speculation).
- `--drafter dflash2|dmtp|mtp` — Selects the drafter bundled inside the model pack.
