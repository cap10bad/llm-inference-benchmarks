#!/usr/bin/env python3
"""Throughput sweep across batch sizes and context lengths.

Runs `vllm bench throughput` (gptq/awq/fp16) or `llama-bench` (gguf) for every
(batch_size, context_length) combination and aggregates the results into a
single JSON document, optionally with a CSV and a heatmap plot. OOM or crash
in one configuration is recorded as a failure and the sweep continues.

Example:
    python benchmarks/throughput_bench.py \
        --model TheBloke/Llama-3.1-8B-GPTQ --format gptq \
        --batch-sizes 1 4 8 16 32 --context-lengths 1024 4096 8192 \
        --output results/gptq_sweep.json --csv results/gptq_sweep.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
logger = logging.getLogger("throughput_bench")

SUPPORTED_FORMATS = ("gguf", "gptq", "awq", "fp16")
SUBPROCESS_TIMEOUT_S = 3600
OUTPUT_LEN = 256


class SweepError(RuntimeError):
    pass


def run_command(cmd: list[str], timeout: int = SUBPROCESS_TIMEOUT_S) -> str:
    logger.info("exec: %s", " ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              env=os.environ.copy())
    except subprocess.TimeoutExpired as exc:
        raise SweepError(f"timed out after {timeout}s: {cmd[0]}") from exc
    except FileNotFoundError as exc:
        raise SweepError(f"executable not found: {cmd[0]}") from exc
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.splitlines()[-15:])
        raise SweepError(f"{cmd[0]} exited {proc.returncode}; stderr tail:\n{tail}")
    return proc.stdout


# --------------------------------------------------------------------------
# Engines
# --------------------------------------------------------------------------


def bench_vllm(args: argparse.Namespace, batch: int, ctx: int) -> dict:
    """One `vllm bench throughput` run; returns token/request throughput."""
    input_len = max(ctx - OUTPUT_LEN, 16)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_path = tmp.name
    cmd = [
        "vllm", "bench", "throughput",
        "--model", args.model,
        "--dtype", "float16",
        "--max-model-len", str(ctx),
        "--input-len", str(input_len),
        "--output-len", str(OUTPUT_LEN),
        "--num-prompts", str(batch * args.rounds),
        "--max-num-seqs", str(batch),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--output-json", out_path,
    ]
    if args.format in ("gptq", "awq"):
        cmd += ["--quantization", args.format]
    if args.tensor_parallel > 1:
        cmd += ["--tensor-parallel-size", str(args.tensor_parallel)]
    try:
        run_command(cmd)
        with open(out_path) as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise SweepError(f"could not read vLLM output JSON: {exc}") from exc
    finally:
        Path(out_path).unlink(missing_ok=True)
    return {
        "tokens_per_sec": data.get("tokens_per_second"),
        "output_tokens_per_sec": data.get("output_tokens_per_second"),
        "requests_per_sec": data.get("requests_per_second"),
    }


def bench_llamacpp(args: argparse.Namespace, batch: int, ctx: int) -> dict:
    """One `llama-bench` run (JSON output mode)."""
    binary = os.environ.get("LLAMA_BENCH_BIN") or shutil.which("llama-bench")
    if not binary:
        raise SweepError("llama-bench not found on PATH (set LLAMA_BENCH_BIN)")
    input_len = max(ctx - OUTPUT_LEN, 16)
    cmd = [
        binary,
        "-m", args.model,
        "-p", str(input_len),
        "-n", str(OUTPUT_LEN),
        "-b", str(max(batch * 256, 512)),
        "-ngl", "999",
        "-r", str(args.rounds),
        "-o", "json",
    ]
    stdout = run_command(cmd)
    try:
        records = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise SweepError(f"could not parse llama-bench JSON: {exc}") from exc
    gen = [r for r in records if r.get("n_gen", 0) > 0]
    if not gen:
        raise SweepError("llama-bench returned no generation records")
    return {
        "tokens_per_sec": gen[-1].get("avg_ts"),
        "output_tokens_per_sec": gen[-1].get("avg_ts"),
        "requests_per_sec": None,
    }


# --------------------------------------------------------------------------
# Sweep driver
# --------------------------------------------------------------------------


def run_sweep(args: argparse.Namespace) -> list[dict]:
    bench = bench_llamacpp if args.format == "gguf" else bench_vllm
    configs = [(b, c) for c in args.context_lengths for b in args.batch_sizes]
    logger.info("sweeping %d configurations", len(configs))

    rows: list[dict] = []
    for i, (batch, ctx) in enumerate(configs, 1):
        logger.info("[%d/%d] batch=%d ctx=%d", i, len(configs), batch, ctx)
        row = {"batch_size": batch, "context_length": ctx,
               "status": "ok", "error": None}
        start = time.monotonic()
        try:
            row.update(bench(args, batch, ctx))
        except SweepError as exc:
            logger.warning("configuration failed (continuing): %s", exc)
            row.update({"status": "failed", "error": str(exc),
                        "tokens_per_sec": None,
                        "output_tokens_per_sec": None,
                        "requests_per_sec": None})
        row["wall_time_s"] = round(time.monotonic() - start, 1)
        rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    logger.info("wrote %s", path)


def write_plot(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_ctx: dict[int, list[dict]] = {}
    for r in rows:
        if r["status"] == "ok" and r.get("output_tokens_per_sec"):
            by_ctx.setdefault(r["context_length"], []).append(r)

    fig, ax = plt.subplots(figsize=(8, 5))
    for ctx, pts in sorted(by_ctx.items()):
        pts.sort(key=lambda r: r["batch_size"])
        ax.plot([p["batch_size"] for p in pts],
                [p["output_tokens_per_sec"] for p in pts],
                marker="o", label=f"ctx={ctx}")
    ax.set_xlabel("batch size")
    ax.set_ylabel("output tokens/sec")
    ax.set_xscale("log", base=2)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    logger.info("wrote %s", path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--format", required=True, choices=SUPPORTED_FORMATS)
    parser.add_argument("--batch-sizes", type=int, nargs="+",
                        default=[1, 4, 8, 16, 32])
    parser.add_argument("--context-lengths", type=int, nargs="+",
                        default=[1024, 4096, 8192])
    parser.add_argument("--rounds", type=int, default=5,
                        help="measured repetitions per configuration")
    parser.add_argument("--tensor-parallel", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--output", type=Path,
                        default=Path("results/throughput_sweep.json"))
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--plot", type=Path, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format=LOG_FORMAT)

    if args.format == "gguf" and not Path(args.model).is_file():
        logger.error("GGUF file not found: %s", args.model)
        return 1
    if min(args.batch_sizes) < 1 or min(args.context_lengths) <= OUTPUT_LEN:
        logger.error("batch sizes must be >= 1 and context lengths > %d", OUTPUT_LEN)
        return 1

    try:
        rows = run_sweep(args)
    except KeyboardInterrupt:
        logger.error("interrupted")
        return 130

    failed = sum(1 for r in rows if r["status"] != "ok")
    document = {
        "model": args.model,
        "format": args.format,
        "output_len": OUTPUT_LEN,
        "rounds": args.rounds,
        "tensor_parallel": args.tensor_parallel,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "configurations": rows,
        "failed_configurations": failed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    logger.info("wrote %s (%d/%d configurations ok)",
                args.output, len(rows) - failed, len(rows))

    if args.csv:
        write_csv(rows, args.csv)
    if args.plot:
        write_plot(rows, args.plot)
    return 0 if failed < len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
