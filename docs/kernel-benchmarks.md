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
| `T=1` (`8` exps) | `NVFP4` (baseline) | `55.10` | `14.23` | `258.25` | `57.6%` | `0.91` |
| `T=1` (`8` exps) | `NVFP4 + Fused Hadamard-16` | `55.60` | `14.23` | `255.95` | `57.1%` | `0.91` |
| `T=1` (`8` exps) | `MXFP8` (full 8-bit) | `101.34` | `26.03` | `256.81` | `57.3%` | `0.50` |
| `T=1` (`8` exps) | `Mixed v8` (`7` FP4 / `1` MX8) | `102.66` | `15.71` | `152.99` | `34.1%` | `0.49` |
| `T=4` (`30` exps) | `NVFP4` (baseline) | `149.87` | `53.38` | `356.19` | `79.5%` | `1.34` |
| `T=4` (`30` exps) | `NVFP4 + Fused Hadamard-16` | `151.68` | `53.38` | `351.95` | `78.6%` | `1.33` |
| `T=4` (`30` exps) | `MXFP8` (full 8-bit) | `259.52` | `97.62` | `376.14` | `84.0%` | `0.78` |
| `T=4` (`30` exps) | `Mixed v8` (`23` FP4 / `7` MX8) | `220.93` | `63.70` | `288.35` | `64.4%` | `0.91` |
| `T=8` (`57` exps) | `NVFP4` (baseline) | `258.42` | `101.46` | `392.61` | `87.6%` | `1.56` |
| `T=8` (`57` exps) | `NVFP4 + Fused Hadamard-16` | `260.85` | `101.46` | `388.95` | `86.8%` | `1.54` |
| `T=8` (`57` exps) | `MXFP8` (full 8-bit) | `463.14` | `185.50` | `400.53` | `89.4%` | `0.87` |
| `T=8` (`57` exps) | `Mixed v8` (`45` FP4 / `12` MX8) | `350.50` | `119.15` | `339.95` | `75.9%` | `1.15` |
| `T=12` (`85` exps) | **`NVFP4` (baseline)** | **`369.06`** | `151.30` | **`409.97`** | **`91.5%`** | `1.64` |
| `T=12` (`85` exps) | **`NVFP4 + Fused Hadamard-16`** | **`373.14`** | `151.30` | **`405.49`** | **`90.5%`** | `1.62` |
| `T=12` (`85` exps) | **`MXFP8` (full 8-bit)** | **`673.92`** | `276.63` | **`410.48`** | **`91.6%`** | `0.90` |
| `T=12` (`85` exps) | **`Mixed v8`** (`66` FP4 / `19` MX8) | **`497.86`** | `179.32` | **`360.18`** | **`80.4%`** | `1.21` |

### Production CUDA Graph + PDL Decode (`Mixed v8`, `--breakdown`)

Inside Aether's captured decode CUDA Graph with Programmatic Dependent Launch (`PDL`) chaining `split_tile_plan -> gate_up_tma -> down_tma -> rows_bf16 -> mx_gate_up -> mx_down` (zero host launch overhead, `64 MiB` L2 flush per iteration):

| Batch `T` (`FP4 / MX8` Exps) | `split_tile_plan` (`us`) | `NVFP4 + Had16` Sub-Plan (`us`) | `MXFP8` Sub-Plan (`us`) | Full `Mixed v8` Graph (`us`) | Achieved BW (`GB/s`) | % of Peak |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `T=1` (`7 / 1`) | `2.69` | `49.7` | `29.5` | **`70.4`** | `223.2` | `49.8%` |
| `T=4` (`23 / 7`) | `2.89` | `117.8` | `76.8` | **`184.9`** | `344.5` | `76.9%` |
| `T=8` (`45 / 12`) | `2.87` | `205.7` | `124.1` | **`322.5`** | `369.5` | `82.5%` |
| `T=12` (`66 / 19`) | **`2.81`** | `290.0` | `187.3` | **`467.9`** | **`383.2`** | **`85.5%`** |

### Key Decode Takeaways

1. **Roofline Saturation at Speculative Window Sizes:** At `T=12` (`85` unique experts), the TMA decode tiles sustain **`91.5%`** of physical GDDR7 peak bandwidth (`410.0 GB/s` of `448.0 GB/s`) for `NVFP4` and **`91.6%`** (`410.5 GB/s`) for `MXFP8`.
2. **~1% Decode Overhead for Fused `H_16 / 4` (Both Gate/Up and Down):** Block-16 Walsh-Hadamard is fused directly in registers inside both `gate_up_tma` and `down_tma` (eliminating the separate `h_pair_had16_kernel` global-memory round-trip). Overhead is just **`+0.50 us` (`+0.91%`)** at `T=1` and **`+4.08 us` (`+1.11%`)** at `T=12`, sustaining **`405.5 GB/s` (`90.5%` of physical DRAM peak)** with zero extra global-memory bytes.
3. **Warp-Parallel `split_tile_plan` + Full Mixed-`v8` PDL Chaining:** Replacing the initial single-thread plan splitter with a 256-thread warp-scan kernel cut `split_tile_plan` to **`2.69-2.89 us`** flat inside a CUDA Graph (down from `17.9-40.9 us` standalone) and enabled full PDL overlap across the `NVFP4 -> MXFP8` sub-plans, lifting mixed `v8` decode to **`383.2 GB/s` (`85.5%` of peak)** at `T=12` and **`70.4 us`** at `T=1`. Bit-exactness is verified by `aether-kernel-bench --verify` (`0` bit mismatches across `T=1, 4, 8, 12, 64`).

---

## 2. Prefill MoE Tensor Cores (Full Gate/Up + SwiGLU + Down)

Measured across all `256` experts on Blackwell tensor cores:

| Tokens `T` (`T*K` Pairs) | `NVFP4` Baseline | `NVFP4 + Fused Hadamard-16` | Hadamard-16 Time Delta | `Mixed v8` (`80/20`) | `MXFP8` (Full 8-bit) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `T=512` (`4,096`) | `1,243.6 us` (`20.72 TFLOP/s`) | **`1,240.6 us` (`20.77 TFLOP/s`)** | **`-0.24%`** | `1,473.0 us` (`17.50 TFLOP/s`) | `2,039.2 us` (`12.64 TFLOP/s`) |
| `T=2048` (`16,384`) | `1,494.4 us` (`68.98 TFLOP/s`) | **`1,505.5 us` (`68.47 TFLOP/s`)** | **`+0.74%`** | `1,779.0 us` (`57.94 TFLOP/s`) | `2,432.4 us` (`42.38 TFLOP/s`) |
| `T=4096` (`32,768`) | `1,894.3 us` (`108.83 TFLOP/s`) | **`1,909.5 us` (`107.97 TFLOP/s`)** | **`+0.80%`** | **`2,363.8 us` (`87.21 TFLOP/s`)** | `3,515.7 us` (`58.64 TFLOP/s`) |

- **Fused Activation Transform Overhead:** Across `T=512` to `T=4096`, fusing `H_16 / 4` directly into token quantization (`quantize_bf16_kernel`) adds **`<0.9%`** total MoE prefill time (`+0.80%` at `T=4096`). Isolated `quantize_tokens` at `T=4096` runs in `110.35 us` (`347.0 GB/s`) without Hadamard vs. `118.80 us` (`322.3 GB/s`) with fused `H_16 / 4`, a difference of **`+8.45 us` (`2.1 ns/token`)** with zero additional global-memory round-trips.
- **Mixed `v8` vs. Full `MXFP8`:** At `T=4096`, `Mixed v8 (80/20)` delivers **`87.21 TFLOP/s`** vs. `58.64 TFLOP/s` for full `MXFP8`, a **`+48.7%`** sustained prefill throughput advantage while preserving 8-bit `MXFP8` precision on the most sensitive experts.

---

## 3. Hardware SASS Resource Usage (`cuobjdump -res-usage`, `sm_120a`)

Static register and spill analysis confirms that fusing the Block-16 Walsh-Hadamard transform into both Blackwell TMA decode kernels causes **zero register spilling** (zero stack and zero local memory usage) and uses **fewer** registers than the baseline kernels:

| Kernel (`sm_120a`) | Registers | Stack (`B`) | Local (`B`) | Shared (`B`) | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `gate_up_tma<2048, GateUpSmall, HAD=false>` | `79` | `0` | `0` | `1,152` | Baseline NVFP4 decode gate/up TMA tile |
| `gate_up_tma<2048, GateUpSmall, HAD=true>` | **`76`** | **`0`** | **`0`** | `1,152` | **Fused `H_16 / 4` uses 3 fewer registers, 0 spill** |
| `down_tma<512, Down, HAD=false>` | `68` | `0` | `0` | `1,152` | Baseline NVFP4 decode down TMA tile |
| `down_tma<512, Down, HAD=true>` | **`66`** | **`0`** | **`0`** | `1,152` | **Fused `H_16 / 4` uses 2 fewer registers, 0 spill** |
| `quantize_bf16_kernel<512, HAD=false>` | `38` | `0` | `0` | `0` | Baseline prefill FP4 activation quantizer |
| `quantize_bf16_kernel<512, HAD=true>` | **`39`** | **`0`** | **`0`** | `0` | **Fused `H_16 / 4`: +1 register, 0 spill** |
| `prefill::fp4::batch_gemm_kernel` | `156` | `0` | `0` | `0` | Blackwell `NVFP4` tensor-core prefill GEMM |
| `prefill::mxfp8::gemm_kernel` | `156-159` | `0` | `0` | `0` | Blackwell `MXFP8` tensor-core prefill GEMM |
| `quantize_mxfp8_kernel` | `19-20` | `0` | `0` | `0` | Prefill `MXFP8` activation quantizer |
| `split_tile_plan_kernel` (256-thread) | **`40`** | **`0`** | **`0`** | `1,280` | Warp-parallel `v8` mixed tile-plan splitter |

---

## 4. DGX Spark (`sm_121`) Compilation Check

All `v8` mixed `NVFP4+MXFP8`, fused Block-16 Hadamard (`gate_up_tma` and `down_tma`), warp-parallel `split_tile_plan_kernel`, and `KVC1` kernels compile cleanly targeting `sm_121` (`-DCMAKE_CUDA_ARCHITECTURES=121`, `qwen4exp`, `0` PTX or SASS errors, passing the `912 B` kernel stack gate), alongside Aether's existing unified-memory detection in `src/runtime/expert_tier.cpp` and Arm64 `sm_121` defaults in `cmake/target_arch.cmake`.

---

## 5. How to Reproduce (Including Nsight Compute `ncu`)

### Build, Verify Bit-Exactness, and Run the Microbenchmark

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DAETHER_MODELS="qwen4exp" \
  -DBUILD_TESTING=OFF
cmake --build build --target aether-kernel-bench -j

# Verify 100% bit-exactness of warp-parallel split_tile_plan and fused down_tma<HAD=true>
./bin/aether-kernel-bench --gpu 0 --verify

# Run full decode + prefill sweep (optional --json output or --breakdown CUDA Graph + PDL timing)
./bin/aether-kernel-bench --gpu 0 --iters 30
./bin/aether-kernel-bench --gpu 0 --iters 30 --breakdown
```

### Profile Individual Kernels Under NVIDIA Nsight Compute (`ncu`)

`aether-kernel-bench` includes a `--ncu <case>` mode (with optional `--T <tokens>` and `--pdl`) that executes a single warmed-up launch for clean `ncu` roofline capture:

```bash
ncu --set full --import-source off -o aether_decode_had16 \
  ./bin/aether-kernel-bench --gpu 0 --ncu decode_nvfp4_had16 --T 12

ncu --set full --import-source off -o aether_prefill_had16 \
  ./bin/aether-kernel-bench --gpu 0 --ncu prefill_nvfp4_had16 --T 4096
```

Supported `--ncu` cases: `decode_nvfp4`, `decode_nvfp4_had16`, `decode_mxfp8`, `decode_v8_mixed`, `prefill_quant_base`, `prefill_quant_had16`, `prefill_nvfp4`, `prefill_nvfp4_had16`, `prefill_mxfp8`, `prefill_v8_mixed`.
