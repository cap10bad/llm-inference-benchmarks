#!/usr/bin/env python3
"""Quantize a causal LM to AWQ with AutoAWQ.

AWQ derives per-channel scales from activation statistics, so unlike GPTQ it
needs only the calibration *texts* (AutoAWQ handles tokenization and stats
collection internally). Defaults match the repo's benchmark configuration:
4-bit, group size 128, zero-point, GEMM kernels.

Example:
    python scripts/quantize_awq.py \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --output-dir models/llama31-8b-awq-4bit
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoTokenizer

logger = logging.getLogger("quantize_awq")
LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

CALIB_SOURCES = ("c4", "wikitext2", "file")
AWQ_VERSIONS = ("GEMM", "GEMV")


def load_calibration_texts(source: str, calib_file: Optional[Path],
                           n_samples: int, seed: int) -> list[str]:
    rng = random.Random(seed)

    if source == "file":
        if calib_file is None or not calib_file.is_file():
            raise FileNotFoundError(f"--calib-file not found: {calib_file}")
        if calib_file.suffix == ".jsonl":
            texts = [json.loads(line)["text"]
                     for line in calib_file.read_text().splitlines()
                     if line.strip()]
        else:
            texts = [p.strip() for p in calib_file.read_text().split("\n\n")
                     if len(p.strip()) > 200]
        if len(texts) < n_samples:
            raise ValueError(f"need {n_samples} passages, file has {len(texts)}")
        return rng.sample(texts, n_samples)

    from datasets import load_dataset

    if source == "c4":
        logger.info("streaming C4 (en) for calibration ...")
        stream = load_dataset("allenai/c4", "en", split="train", streaming=True)
        stream = stream.shuffle(seed=seed, buffer_size=10_000)
        texts = []
        for record in stream:
            if len(record["text"]) > 1000:
                texts.append(record["text"])
            if len(texts) >= n_samples:
                break
        return texts

    if source == "wikitext2":
        data = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        texts = [t for t in data["text"] if len(t) > 500]
        return rng.sample(texts, min(n_samples, len(texts)))

    raise ValueError(f"unknown calibration source: {source}")


def quantize(args: argparse.Namespace) -> None:
    from awq import AutoAWQForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for AWQ quantization")

    quant_config = {
        "w_bit": args.bits,
        "q_group_size": args.group_size,
        "zero_point": not args.no_zero_point,
        "version": args.kernel_version,
    }
    logger.info("quant config: %s", quant_config)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, use_fast=True, trust_remote_code=args.trust_remote_code)
    calib_texts = load_calibration_texts(args.calib_source, args.calib_file,
                                         args.n_samples, args.seed)
    logger.info("loaded %d calibration passages", len(calib_texts))

    logger.info("loading %s (fp16) ...", args.model)
    model = AutoAWQForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )

    logger.info("running AWQ search + quantization (%d-bit, g%d, %s) ...",
                args.bits, args.group_size, args.kernel_version)
    start = time.monotonic()
    model.quantize(
        tokenizer,
        quant_config=quant_config,
        calib_data=calib_texts,
        max_calib_seq_len=args.seq_len,
    )
    elapsed = time.monotonic() - start
    logger.info("quantization finished in %.1f min", elapsed / 60)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(out_dir), safetensors=True)
    tokenizer.save_pretrained(str(out_dir))

    manifest = {
        "source_model": args.model,
        "method": "awq",
        "bits": args.bits,
        "group_size": args.group_size,
        "zero_point": not args.no_zero_point,
        "kernel_version": args.kernel_version,
        "calibration": {
            "source": args.calib_source,
            "n_samples": args.n_samples,
            "seq_len": args.seq_len,
            "seed": args.seed,
        },
        "quantization_time_s": round(elapsed, 1),
        "autoawq_version": _pkg_version("autoawq"),
        "torch_version": torch.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out_dir / "quantization_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    logger.info("saved quantized model + manifest to %s", out_dir)


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True,
                        help="HF model id or local checkpoint directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bits", type=int, default=4, choices=(4,),
                        help="AutoAWQ supports 4-bit weights")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--no-zero-point", action="store_true",
                        help="disable asymmetric zero-point quantization")
    parser.add_argument("--kernel-version", choices=AWQ_VERSIONS, default="GEMM",
                        help="GEMM is faster at batch>1; GEMV at batch=1")
    parser.add_argument("--calib-source", choices=CALIB_SOURCES, default="c4")
    parser.add_argument("--calib-file", type=Path, default=None,
                        help="local .txt/.jsonl calibration data (with --calib-source file)")
    parser.add_argument("--n-samples", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format=LOG_FORMAT)
    try:
        quantize(args)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        logger.error("quantization failed: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.error("interrupted")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
