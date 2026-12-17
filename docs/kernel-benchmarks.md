# Blackwell Kernel Roofline & Microbenchmarks

<p align="center">
  <img src="assets/kernel-roofline.png" alt="Aether v1.0.0 Blackwell Kernel Roofline & Microbenchmarks on RTX 5060 Ti (sm_120)" width="100%">
</p>

This document reports standalone hardware-level kernel measurements for Aether's Blackwell (`sm_120` / `sm_121`) Mixture-of-Experts kernels: native `NVFP4`, register-fused Block-16 Walsh-Hadamard (`H_16 / 4`), full `MXFP8`, and mixed per-expert `v8` (`80% NVFP4 / 20% MXFP8`).

All measurements come directly from the standalone `aether-kernel-bench` binary included in this repository (`src/program/kernel_bench.cpp`), with zero model download required.

---

## Test Hardware & Methodology

- **GPU:** `NVIDIA GeForce RTX 5060 Ti 16 GB` (`sm_120`, `36 SMs`, `448.03 GB/s` theoretical GDDR7 peak, `32 MiB` L2 cache), idle during measurement (`--gpu 1`).
- **MoE Geometry (`Qwen4-35B-A3B`):** `H = 2048`, `F = 512`, `E = 256` experts, `K = 8` active experts per token.
  - `NVFP4` expert blob: `1,769,616 B` (`1.69 MiB`)
  - `MXFP8` expert blob: `3,244,032 B` (`3.09 MiB`)
  - Mixed `v8` split: `80% NVFP4 / 20% MXFP8` (deterministic routing seed across all variants).
- **Cold DRAM Discipline (Decode):** Before every timed decode iteration (`--iters 30`), a `64 MiB` L2 flush buffer (`2x` physical L2) is overwritten so expert weight reads always measure true GDDR7 bandwidth rather than L2 residency.
- **Compiler / SASS Inspection:** CUDA `13.2` (`sm_120a`), verified via `cuobjdump -res-usage`.

---

## 1. Decode MoE TMA Tiles (Cold DRAM)

Measured across token batch sizes from single-token decode (`T=1`) to full speculative verify windows (`T=12`, matching `--drafter dflash2 --spec 12`):

| Batch `T` (Unique Exps) | Kernel | Time (`us`) | Weight + Act Bytes (`MB`) | Achieved BW (`GB/s`) | % of `448.0 GB/s` Peak | TFLOP/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `T=1` (`8` exps) | `NVFP4` (baseline) | `56.27` | `14.23` | `252.89` | `56.4%` | `0.89` |
| `T=1` (`8` exps) | `NVFP4 + Hadamard-16` | `64.58` | `14.23` | `220.37` | `49.2%` | `0.78` |
| `T=1` (`8` exps) | `MXFP8` (full 8-bit) | `99.89` | `26.03` | `260.55` | `58.2%` | `0.50` |
| `T=1` (`8` exps) | `Mixed v8` (`7` FP4 / `1` MX8) | `113.62` | `15.71` | `138.23` | `30.9%` | `0.44` |
| `T=4` (`30` exps) | `NVFP4` (baseline) | `148.51` | `53.38` | `359.46` | `80.2%` | `1.36` |
| `T=4` (`30` exps) | `NVFP4 + Hadamard-16` | `157.46` | `53.38` | `339.04` | `75.7%` | `1.28` |
| `T=4` (`30` exps) | `MXFP8` (full 8-bit) | `259.55` | `97.62` | `376.09` | `83.9%` | `0.78` |
| `T=4` (`30` exps) | `Mixed v8` (`23` FP4 / `7` MX8) | `239.62` | `63.70` | `265.86` | `59.3%` | `0.84` |
| `T=8` (`57` exps) | `NVFP4` (baseline) | `256.40` | `101.46` | `395.70` | `88.3%` | `1.57` |
| `T=8` (`57` exps) | `NVFP4 + Hadamard-16` | `265.60` | `101.46` | `382.00` | `85.3%` | `1.52` |
| `T=8` (`57` exps) | `MXFP8` (full 8-bit) | `462.59` | `185.50` | `401.00` | `89.5%` | `0.87` |
| `T=8` (`57` exps) | `Mixed v8` (`45` FP4 / `12` MX8) | `382.83` | `119.15` | `311.24` | `69.5%` | `1.05` |
| `T=12` (`85` exps) | **`NVFP4` (baseline)** | **`367.58`** | `151.30` | **`411.61`** | **`91.9%`** | `1.64` |
| `T=12` (`85` exps) | **`NVFP4 + Hadamard-16`** | **`379.50`** | `151.30` | **`398.68`** | **`89.0%`** | `1.59` |
| `T=12` (`85` exps) | **`MXFP8` (full 8-bit)** | **`672.38`** | `276.63` | **`411.41`** | **`91.8%`** | `0.90` |
| `T=12` (`85` exps) | **`Mixed v8`** (`66` FP4 / `19` MX8) | **`533.36`** | `179.32` | **`336.20`** | **`75.0%`** | `1.13` |

### Key Decode Takeaways

1. **Roofline Saturation at Speculative Window Sizes:** At `T=12` (`85` unique experts), the TMA decode tiles sustain **`91.9%`** of physical GDDR7 peak bandwidth (`411.6 GB/s` of `448.0 GB/s`) for `NVFP4` and **`91.8%`** (`411.4 GB/s`) for `MXFP8`.
2. **Near-Zero Decode Overhead for Fused `H_16 / 4`:** Register-level Block-16 Walsh-Hadamard adds `+8.3 us` at `T=1` and only **`+11.9 us` (`+3.2%`)** at `T=12`, sustaining **`89.0%`** of physical DRAM peak with zero extra global-memory weight or activation traffic.
3. **Bottleneck Identified by Profiling (`split_tile_plan_kernel`):** Mixed `v8` currently trails uniform `NVFP4`/`MXFP8` in bandwidth efficiency (`30.9%` at `T=1` to `75.0%` at `T=12`) primarily because `split_tile_plan_kernel` in `src/cuda/moe_tile.cu` runs on a single thread (`dim3(1), dim3(1)`) scanning the active tile list sequentially:
   - `T=1`: `17.90 us` (`15.8%` of `v8_mixed` time)
   - `T=4`: `24.85 us` (`10.4%`)
   - `T=8`: `33.07 us` (`8.6%`)
   - `T=12`: `40.94 us` (`7.7%`)
   Replacing this single-thread loop with a single-warp (`32`-thread) ballot/prefix-sum partition is a straightforward upcoming optimization for mixed `v8` decode latency.

---

## 2. Prefill MoE Tensor Cores (Full Gate/Up + SwiGLU + Down)

Measured across all `256` experts on Blackwell tensor cores:

| Tokens `T` (`T*K` Pairs) | `NVFP4` Baseline | `NVFP4 + Fused Hadamard-16` | Hadamard-16 Time Delta | `Mixed v8` (`80/20`) | `MXFP8` (Full 8-bit) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `T=512` (`4,096`) | `1,240.3 us` (`20.78 TFLOP/s`) | **`1,241.1 us` (`20.76 TFLOP/s`)** | **`+0.06%`** | `1,473.4 us` (`17.49 TFLOP/s`) | `2,037.9 us` (`12.65 TFLOP/s`) |
| `T=2048` (`16,384`) | `1,498.2 us` (`68.80 TFLOP/s`) | **`1,513.0 us` (`68.13 TFLOP/s`)** | **`+0.99%`** | `1,744.8 us` (`59.08 TFLOP/s`) | `2,427.0 us` (`42.47 TFLOP/s`) |
| `T=4096` (`32,768`) | `1,896.2 us` (`108.72 TFLOP/s`) | **`1,907.6 us` (`108.07 TFLOP/s`)** | **`+0.60%`** | **`2,318.9 us` (`88.91 TFLOP/s`)** | `3,508.2 us` (`58.76 TFLOP/s`) |

- **Fused Activation Transform Overhead:** Across `T=512` to `T=4096`, fusing `H_16 / 4` directly into token quantization (`quantize_bf16_kernel`) adds **`<1.0%`** total MoE prefill time (`+0.60%` at `T=4096`). Isolated `quantize_tokens` at `T=4096` runs in `110.70 us` (`345.9 GB/s`) without Hadamard vs. `120.14 us` (`318.7 GB/s`) with fused `H_16 / 4`, a difference of **`+9.44 us` (`2.3 ns/token`)** with zero additional global-memory round-trips.
- **Mixed `v8` vs. Full `MXFP8`:** At `T=4096`, `Mixed v8 (80/20)` delivers **`88.91 TFLOP/s`** vs. `58.76 TFLOP/s` for full `MXFP8`, a **`+51.3%`** sustained prefill throughput advantage while preserving 8-bit `MXFP8` precision on the most sensitive experts.

---

## 3. Hardware SASS Resource Usage (`cuobjdump -res-usage`, `sm_120a`)

Static register and spill analysis confirms that fusing the Block-16 Walsh-Hadamard transform into the Blackwell kernels causes **zero register spilling** (zero stack and zero local memory usage):

| Kernel (`sm_120a`) | Registers | Stack (`B`) | Local (`B`) | Shared (`B`) | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `gate_up_tma<2048, GateUpSmall, HAD=false>` | `79` | `0` | `0` | `1,152` | Baseline NVFP4 decode TMA tile |
| `gate_up_tma<2048, GateUpSmall, HAD=true>` | **`76`** | **`0`** | **`0`** | `1,152` | **Fused `H_16 / 4` uses 3 fewer registers, 0 spill** |
| `quantize_bf16_kernel<512, HAD=false>` | `38` | `0` | `0` | `0` | Baseline prefill FP4 activation quantizer |
| `quantize_bf16_kernel<512, HAD=true>` | **`39`** | **`0`** | **`0`** | `0` | **Fused `H_16 / 4`: +1 register, 0 spill** |
| `down_tma<512>` (`Down` / `DownWide`) | `68` / `96` | `0` | `0` | `0` | NVFP4 decode down-projection TMA tile |
| `prefill::fp4::batch_gemm_kernel` | `156` | `0` | `0` | `0` | Blackwell `NVFP4` tensor-core prefill GEMM |
| `prefill::mxfp8::gemm_kernel` | `156-159` | `0` | `0` | `0` | Blackwell `MXFP8` tensor-core prefill GEMM |
| `quantize_mxfp8_kernel` | `19-20` | `0` | `0` | `0` | Prefill `MXFP8` activation quantizer |
| `rows_had16_kernel` / `h_pair_had16_kernel` | `25` / `26` | `0` | `0` | `0` | Auxiliary register-only `H_16 / 4` kernels |
| `split_tile_plan_kernel` | `40` | `0` | `0` | `0` | Single-thread `v8` mixed tile-plan splitter |

---

## 4. DGX Spark (`sm_121`) Compilation Check

All new `v8` mixed `NVFP4+MXFP8`, fused Block-16 Hadamard, and `KVC1` kernels compile cleanly targeting `sm_121` (`-DCMAKE_CUDA_ARCHITECTURES=121`, `qwen4exp`, `426/426` targets, `0` PTX or SASS errors), alongside Aether's existing unified-memory detection in `src/runtime/expert_tier.cpp` and Arm64 `sm_121` defaults in `cmake/target_arch.cmake`.

---

## 5. How to Reproduce (Including Nsight Compute `ncu`)

### Build and Run the Microbenchmark

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DAETHER_MODELS="qwen4exp" \
  -DBUILD_TESTING=OFF
cmake --build build --target aether-kernel-bench -j

# Run full decode + prefill sweep (writes optional --json report)
./bin/aether-kernel-bench --gpu 0 --iters 30 --json kernel_bench.json
```

### Profile Individual Kernels Under NVIDIA Nsight Compute (`ncu`)

`aether-kernel-bench` includes a `--ncu <case>` mode that executes a single warmed-up launch for clean `ncu` roofline capture:

```bash
ncu --set full --import-source off -o aether_decode_had16 \
  ./bin/aether-kernel-bench --gpu 0 --ncu decode_had16 --T 12

ncu --set full --import-source off -o aether_prefill_had16 \
  ./bin/aether-kernel-bench --gpu 0 --ncu prefill_had16 --T 4096
```

Supported `--ncu` cases: `decode_nvfp4`, `decode_had16`, `decode_mxfp8`, `decode_mixed`, `prefill_nvfp4`, `prefill_had16`, `prefill_mxfp8`, `prefill_mixed`.
