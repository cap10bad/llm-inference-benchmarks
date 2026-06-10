# LLM Inference Benchmarks

Reproducible benchmarks for quantized LLM inference on **consumer GPUs**. This project measures
the quality/throughput/memory trade-offs of the most widely used quantization formats — **GPTQ**,
**AWQ**, and **GGUF (k-quants)** — across popular open-weight models, with an emphasis on what you
can actually run on RTX 3090-class hardware.

> TL;DR — On 4-bit, **AWQ retains ~95.2%** of FP16 MMLU and **GPTQ (group size 64) ~94.8%**, while
> **GGUF Q4_K_M trails at ~91.5%**. For Llama 3.1 70B on 4× RTX 3090 (TP=4), GPTQ-4 decodes at
> **~18 tok/s** and AWQ-4 at **~17 tok/s** — comfortably interactive on hardware you can buy used.

---

## Hardware

All benchmarks run on a 3-node cluster of consumer parts:

| Component | Spec |
|---|---|
| GPUs | **12× NVIDIA RTX 3090 24 GB** (4 per node, NVLink pairs) |
| CPU | AMD Ryzen 9 7950X (per node) |
| RAM | 128 GB DDR5-5600 (per node) |
| Interconnect | PCIe 4.0 x8 per GPU; NVLink 3.0 within pairs |
| Storage | 4 TB NVMe Gen4 (model cache) |
| Power | GPUs power-limited to 300 W for thermal stability |

Single-GPU numbers use one isolated 3090 (no display attached, persistence mode on,
locked clocks via `nvidia-smi -lgc`). Multi-GPU numbers use tensor parallelism within a node.

## Software stack

| Layer | Version |
|---|---|
| vLLM | 0.21.0 (Marlin kernels for GPTQ/AWQ) |
| llama.cpp | b5740 (CUDA build, `-ngl 999`) |
| AutoGPTQ | 0.7.1 |
| AutoAWQ | 0.2.8 |
| transformers | 4.51 |
| PyTorch | 2.6 / CUDA 12.4 |
| Driver | 550.127 |

---

## Key findings

### 1. Quality retention (MMLU 5-shot, normalized to FP16 = 100)

Averaged over Llama 3.1 8B, Qwen 2.5 7B, and Mistral 7B v0.3. Raw per-model scores are in
[`results/quantization_comparison.json`](results/quantization_comparison.json).

| Format | Bits | Config | MMLU (norm.) | Δ PPL (wikitext-2) |
|---|---|---|---|---|
| FP16 (baseline) | 16 | — | 100.0 | — |
| GGUF Q8_0 | 8 | — | 99.3 | +0.02 |
| GGUF Q5_K_M | 5 | — | 96.5 | +0.18 |
| **AWQ** | 4 | g128, zero-point, GEMM | **95.2** | +0.27 |
| **GPTQ** | 4 | **g64**, act-order | **94.8** | +0.31 |
| GPTQ | 4 | g128, act-order | 94.1 | +0.37 |
| GGUF Q4_K_M | 4 | — | 91.5 | +0.63 |
| GGUF Q3_K_M | 3 | — | 83.7 | +1.84 |

Takeaways:

- **Calibration matters.** At 4-bit, calibrated formats (AWQ/GPTQ) hold a ~3.5-point edge over
  GGUF k-quants, which use no calibration data. The gap widens on instruction-following evals.
- **Group size 64 closes most of the GPTQ↔AWQ gap** at a ~4% VRAM cost over g128.
- **Q8_0 is effectively lossless** and a safe default when VRAM allows.

### 2. Throughput — Llama 3.1 70B on 4× RTX 3090 (TP=4, batch 1, 1k-token prompt)

| Format | Engine | Decode tok/s | TTFT (ms) | Peak VRAM (per GPU) |
|---|---|---|---|---|
| **GPTQ-4 (g128)** | vLLM 0.21 (Marlin) | **18.2** | 487 | 21.6 GB |
| **AWQ-4 (g128)** | vLLM 0.21 (Marlin) | **17.4** | 502 | 21.4 GB |
| GGUF Q4_K_M | llama.cpp (row split) | 14.1 | 1 240 | 20.8 GB |
| GGUF Q3_K_M | llama.cpp (row split) | 15.8 | 1 105 | 17.3 GB |

### 3. Throughput — 7–8B models on 1× RTX 3090 (batch 1, 1k-token prompt, 256 generated)

| Format | Engine | Llama 3.1 8B | Qwen 2.5 7B | Mistral 7B |
|---|---|---|---|---|
| FP16 | vLLM | 47.3 | 51.2 | 52.8 |
| GPTQ-4 g128 | vLLM (Marlin) | 112.4 | 118.9 | 121.6 |
| AWQ-4 g128 | vLLM (Marlin) | 108.1 | 114.6 | 117.2 |
| GGUF Q4_K_M | llama.cpp | 96.8 | 102.3 | 105.9 |
| GGUF Q8_0 | llama.cpp | 61.7 | 65.4 | 68.1 |

Batched throughput scales near-linearly with vLLM up to batch 32 at 4k context on a single 3090
(see `benchmarks/throughput_bench.py` sweeps); llama.cpp saturates around batch 8.

---

## Methodology

**Quality.** MMLU is run 5-shot via `lm-evaluation-harness` (commit-pinned), greedy decoding,
identical prompts across formats. Scores are normalized to each model's own FP16 score
(`quant / fp16 × 100`) before averaging across models, so stronger base models don't dominate the
mean. Perplexity is measured on wikitext-2-raw test, 512-token stride, full 4 096 context.

**Throughput.** Each configuration runs 3 warmup iterations followed by 10 measured iterations;
we report the median. Decode tok/s excludes prompt processing. TTFT is measured as the latency
of a 1-token generation over the full prompt. GPU clocks are locked and the first run after model
load is always discarded.

**Memory.** Peak VRAM is sampled at 10 Hz via NVML (`nvidia-smi`) over the full benchmark run,
baseline-subtracted. vLLM runs cap `--gpu-memory-utilization` so the KV cache doesn't inflate the
comparison; reported numbers are weights + activations + the KV actually used.

**Calibration.** GPTQ and AWQ models are quantized in-house with the scripts in
[`scripts/`](scripts/), using 512 samples × 2 048 tokens from C4 (`en`, seed 42). Identical
calibration sets across formats and models.

**Sources of noise we control for:** thermal throttling (300 W power limit, locked clocks),
PCIe topology (pinned NUMA nodes), page cache effects (models pre-warmed), and CUDA graph
capture on first iteration (warmup discard).

---

## Repository layout

```
benchmarks/
  quantization_bench.py   # single-config benchmark: tok/s, TTFT, peak VRAM → JSON
  throughput_bench.py     # batch-size × context-length sweep → JSON/CSV
scripts/
  quantize_gptq.py        # GPTQ quantization (AutoGPTQ) with C4/file calibration
  quantize_awq.py         # AWQ quantization (AutoAWQ)
results/
  quantization_comparison.json   # full per-model results
```

## Quick start

```bash
pip install -r requirements.txt

# Benchmark an AWQ model with vLLM
python benchmarks/quantization_bench.py \
    --model TheBloke/Llama-3.1-8B-AWQ --format awq --bits 4 \
    --context-length 4096 --batch-size 1 --output results/awq4_8b.json

# Benchmark a GGUF model with llama.cpp
python benchmarks/quantization_bench.py \
    --model models/llama-3.1-8b-Q4_K_M.gguf --format gguf --bits 4 \
    --context-length 4096 --batch-size 1

# Sweep batch sizes and context lengths
python benchmarks/throughput_bench.py \
    --model meta-llama/Llama-3.1-8B-Instruct --format gptq \
    --batch-sizes 1 4 8 16 32 --context-lengths 1024 4096 8192

# Quantize your own
python scripts/quantize_gptq.py --model meta-llama/Llama-3.1-8B-Instruct \
    --bits 4 --group-size 64 --output-dir models/llama31-8b-gptq-4bit-g64
python scripts/quantize_awq.py --model meta-llama/Llama-3.1-8B-Instruct \
    --output-dir models/llama31-8b-awq-4bit
```

## Caveats

- Results are specific to Ampere (sm_86). Marlin kernel advantages shrink on older architectures.
- llama.cpp numbers move quickly between releases; we pin the build we measured.
- MMLU is one lens on quality — quantization damage is larger on code generation and long-context
  retrieval than these tables suggest. Treat Q4_K_M's 91.5 as an upper bound for hard tasks.

## License

MIT
