#!/usr/bin/env python3
"""Benchmark a single quantized-model configuration.

Measures decode throughput (tok/s), time-to-first-token (TTFT), and peak VRAM
for one (model, format, bits, context, batch) tuple and emits a JSON record.

Engines are invoked as subprocesses so that each run starts from a cold CUDA
context and crashes/OOMs in the engine never take the harness down:

  * gguf       -> llama.cpp (`llama-cli`, CUDA build)
  * gptq, awq  -> vLLM (`vllm bench latency`, Marlin kernels)

Example:
    python benchmarks/quantization_bench.py \
        --model models/llama-3.1-8b-Q4_K_M.gguf --format gguf --bits 4 \
        --context-length 4096 --batch-size 1 --output results/q4km.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
logger = logging.getLogger("quantization_bench")

SUPPORTED_FORMATS = ("gguf", "gptq", "awq")
DEFAULT_PROMPT_TOKENS = 1024
DEFAULT_OUTPUT_TOKENS = 256
WARMUP_ITERS = 3
MEASURED_ITERS = 10
SUBPROCESS_TIMEOUT_S = 1800


class BenchmarkError(RuntimeError):
    """Raised when an engine invocation fails or its output cannot be parsed."""


@dataclass
class BenchmarkResult:
    model: str
    format: str
    bits: int
    engine: str
    context_length: int
    batch_size: int
    prompt_tokens: int
    output_tokens: int
    decode_tokens_per_sec: float
    ttft_ms: float
    peak_vram_mib: Optional[int]
    iterations: int
    timestamp: str
    gpu_name: Optional[str] = None
    raw: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# GPU monitoring
# --------------------------------------------------------------------------


class GPUMonitor:
    """Samples GPU memory via nvidia-smi on a background thread.

    Records the peak of summed memory.used across visible GPUs, minus the
    baseline captured at start, so the number reflects what the benchmark
    itself allocated.
    """

    def __init__(self, interval_s: float = 0.1):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._baseline_mib = 0
        self.peak_mib: Optional[int] = None
        self.gpu_name: Optional[str] = None
        self._available = shutil.which("nvidia-smi") is not None
        if not self._available:
            logger.warning("nvidia-smi not found; VRAM will not be reported")

    def _sample(self) -> Optional[int]:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,name",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=True,
            ).stdout
        except (subprocess.SubprocessError, OSError) as exc:
            logger.debug("nvidia-smi sample failed: %s", exc)
            return None
        total = 0
        for line in out.strip().splitlines():
            mem, _, name = line.partition(",")
            try:
                total += int(mem.strip())
            except ValueError:
                return None
            if self.gpu_name is None:
                self.gpu_name = name.strip()
        return total

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            sample = self._sample()
            if sample is not None:
                used = sample - self._baseline_mib
                if self.peak_mib is None or used > self.peak_mib:
                    self.peak_mib = used

    def __enter__(self) -> "GPUMonitor":
        if self._available:
            self._baseline_mib = self._sample() or 0
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


# --------------------------------------------------------------------------
# Subprocess helper
# --------------------------------------------------------------------------


def run_command(cmd: list[str], timeout: int = SUBPROCESS_TIMEOUT_S,
                env: Optional[dict] = None) -> subprocess.CompletedProcess:
    logger.info("exec: %s", " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            env={**os.environ, **(env or {})},
        )
    except subprocess.TimeoutExpired as exc:
        raise BenchmarkError(f"command timed out after {timeout}s: {cmd[0]}") from exc
    except FileNotFoundError as exc:
        raise BenchmarkError(f"executable not found: {cmd[0]}") from exc
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.splitlines()[-15:])
        raise BenchmarkError(
            f"{cmd[0]} exited with code {proc.returncode}; stderr tail:\n{tail}"
        )
    return proc


# --------------------------------------------------------------------------
# llama.cpp (GGUF)
# --------------------------------------------------------------------------

# llama.cpp prints, e.g.:
#   llama_perf_context_print: prompt eval time = 412.31 ms / 1024 tokens (...)
#   llama_perf_context_print:        eval time = 2645.10 ms / 255 runs ( 10.37 ms per token, 96.41 tokens per second)
_PROMPT_RE = re.compile(
    r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens")
_EVAL_RE = re.compile(
    r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?"
    r"([\d.]+)\s*tokens per second", re.DOTALL)


class LlamaCppRunner:
    """Benchmarks a GGUF model via llama-cli timing output."""

    engine = "llama.cpp"

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.binary = self._find_binary()
        if not Path(args.model).is_file():
            raise BenchmarkError(f"GGUF file not found: {args.model}")

    @staticmethod
    def _find_binary() -> str:
        candidate = os.environ.get("LLAMA_CPP_BIN")
        if candidate:
            if not shutil.which(candidate) and not Path(candidate).is_file():
                raise BenchmarkError(f"LLAMA_CPP_BIN does not exist: {candidate}")
            return candidate
        for name in ("llama-cli", "main"):
            found = shutil.which(name)
            if found:
                return found
        raise BenchmarkError(
            "llama.cpp binary not found; install llama.cpp and ensure "
            "llama-cli is on PATH, or set LLAMA_CPP_BIN")

    def _invoke(self, n_predict: int) -> tuple[float, int, float, int, float]:
        prompt = "The quick brown fox jumps over the lazy dog. " * (
            self.args.prompt_tokens // 9 + 1)
        cmd = [
            self.binary,
            "-m", self.args.model,
            "-p", prompt,
            "-n", str(n_predict),
            "-c", str(self.args.context_length),
            "-b", str(max(self.args.batch_size, 512)),
            "-ngl", "999",
            "--temp", "0",
            "--no-display-prompt",
            "--simple-io",
        ]
        proc = run_command(cmd)
        timings = proc.stderr
        prompt_m = _PROMPT_RE.search(timings)
        eval_m = _EVAL_RE.search(timings)
        if not prompt_m or not eval_m:
            raise BenchmarkError(
                "could not parse llama.cpp timings; last stderr lines:\n"
                + "\n".join(timings.splitlines()[-10:]))
        prompt_ms, prompt_toks = float(prompt_m.group(1)), int(prompt_m.group(2))
        eval_ms, eval_runs = float(eval_m.group(1)), int(eval_m.group(2))
        tok_per_sec = float(eval_m.group(3))
        return prompt_ms, prompt_toks, eval_ms, eval_runs, tok_per_sec

    def run(self) -> dict:
        logger.info("warmup: %d iterations", WARMUP_ITERS)
        for _ in range(WARMUP_ITERS):
            self._invoke(n_predict=16)

        decode_speeds, ttfts = [], []
        for i in range(MEASURED_ITERS):
            prompt_ms, _, eval_ms, eval_runs, tps = self._invoke(
                n_predict=self.args.output_tokens)
            per_token_ms = eval_ms / max(eval_runs, 1)
            ttfts.append(prompt_ms + per_token_ms)
            decode_speeds.append(tps)
            logger.info("iter %2d/%d: %.1f tok/s, ttft %.0f ms",
                        i + 1, MEASURED_ITERS, tps, ttfts[-1])

        return {
            "decode_tokens_per_sec": statistics.median(decode_speeds),
            "ttft_ms": statistics.median(ttfts),
            "raw": {
                "decode_tokens_per_sec_all": decode_speeds,
                "ttft_ms_all": ttfts,
            },
        }


# --------------------------------------------------------------------------
# vLLM (GPTQ / AWQ)
# --------------------------------------------------------------------------


class VllmRunner:
    """Benchmarks GPTQ/AWQ checkpoints via `vllm bench latency`.

    Two passes: a full-generation pass for decode throughput, and an
    output-len=1 pass whose end-to-end latency approximates TTFT.
    """

    engine = "vllm"

    def __init__(self, args: argparse.Namespace):
        self.args = args
        if shutil.which("vllm") is None:
            raise BenchmarkError("`vllm` CLI not found; pip install vllm>=0.21.0")

    def _bench_latency(self, output_len: int, num_iters: int) -> dict:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            out_path = tmp.name
        cmd = [
            "vllm", "bench", "latency",
            "--model", self.args.model,
            "--quantization", self.args.format,
            "--dtype", "float16",
            "--max-model-len", str(self.args.context_length),
            "--input-len", str(self.args.prompt_tokens),
            "--output-len", str(output_len),
            "--batch-size", str(self.args.batch_size),
            "--num-iters-warmup", str(WARMUP_ITERS),
            "--num-iters", str(num_iters),
            "--output-json", out_path,
        ]
        if self.args.tensor_parallel > 1:
            cmd += ["--tensor-parallel-size", str(self.args.tensor_parallel)]
        try:
            run_command(cmd)
            with open(out_path) as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            raise BenchmarkError(f"could not read vLLM output JSON: {exc}") from exc
        finally:
            Path(out_path).unlink(missing_ok=True)

    def run(self) -> dict:
        logger.info("vLLM pass 1/2: decode throughput "
                    "(%d measured iters)", MEASURED_ITERS)
        gen = self._bench_latency(self.args.output_tokens, MEASURED_ITERS)
        logger.info("vLLM pass 2/2: TTFT (output_len=1)")
        first = self._bench_latency(1, MEASURED_ITERS)

        gen_latency = gen.get("avg_latency")
        ttft_s = first.get("avg_latency")
        if gen_latency is None or ttft_s is None:
            raise BenchmarkError(f"unexpected vLLM JSON keys: {sorted(gen)}")

        # avg_latency covers prefill + decode of the whole batch; subtract the
        # prefill estimate so reported tok/s is decode-only.
        decode_s = max(gen_latency - ttft_s, 1e-6)
        decode_tps = (self.args.output_tokens - 1) * self.args.batch_size / decode_s

        return {
            "decode_tokens_per_sec": decode_tps,
            "ttft_ms": ttft_s * 1000.0,
            "raw": {"generation_pass": gen, "ttft_pass": first},
        }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True,
                        help="HF model id / local dir (gptq, awq) or .gguf path (gguf)")
    parser.add_argument("--format", required=True, choices=SUPPORTED_FORMATS)
    parser.add_argument("--bits", type=int, required=True, choices=(2, 3, 4, 5, 6, 8),
                        help="weight bit-width (recorded in output; must match the checkpoint)")
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-tokens", type=int, default=DEFAULT_PROMPT_TOKENS)
    parser.add_argument("--output-tokens", type=int, default=DEFAULT_OUTPUT_TOKENS)
    parser.add_argument("--tensor-parallel", type=int, default=1,
                        help="tensor-parallel size (vLLM formats only)")
    parser.add_argument("--output", type=Path, default=None,
                        help="write result JSON here (default: stdout)")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size < 1:
        raise BenchmarkError("--batch-size must be >= 1")
    if args.prompt_tokens + args.output_tokens > args.context_length:
        raise BenchmarkError(
            f"prompt_tokens ({args.prompt_tokens}) + output_tokens "
            f"({args.output_tokens}) exceeds --context-length ({args.context_length})")
    if args.format == "gguf" and args.tensor_parallel != 1:
        raise BenchmarkError("--tensor-parallel applies to gptq/awq (vLLM) only")


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format=LOG_FORMAT)

    try:
        validate_args(args)
        runner = (LlamaCppRunner if args.format == "gguf" else VllmRunner)(args)
        logger.info("benchmarking %s [%s, %d-bit] ctx=%d batch=%d via %s",
                    args.model, args.format, args.bits,
                    args.context_length, args.batch_size, runner.engine)
        with GPUMonitor() as monitor:
            metrics = runner.run()
    except BenchmarkError as exc:
        logger.error("benchmark failed: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.error("interrupted")
        return 130

    result = BenchmarkResult(
        model=args.model,
        format=args.format,
        bits=args.bits,
        engine=runner.engine,
        context_length=args.context_length,
        batch_size=args.batch_size,
        prompt_tokens=args.prompt_tokens,
        output_tokens=args.output_tokens,
        decode_tokens_per_sec=round(metrics["decode_tokens_per_sec"], 2),
        ttft_ms=round(metrics["ttft_ms"], 1),
        peak_vram_mib=monitor.peak_mib,
        iterations=MEASURED_ITERS,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        gpu_name=monitor.gpu_name,
        raw=metrics.get("raw", {}),
    )

    payload = json.dumps(asdict(result), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
        logger.info("wrote %s", args.output)
    else:
        print(payload)

    logger.info("done: %.1f tok/s, TTFT %.0f ms, peak VRAM %s MiB",
                result.decode_tokens_per_sec, result.ttft_ms,
                result.peak_vram_mib if result.peak_vram_mib is not None else "n/a")
    return 0


if __name__ == "__main__":
    sys.exit(main())
