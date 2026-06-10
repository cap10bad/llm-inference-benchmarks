#!/usr/bin/env python3
"""Quantize a causal LM to GPTQ with AutoGPTQ.

Calibration data comes from C4 (default), wikitext-2, or a local text/JSONL
file, so quantization runs are reproducible across models and formats. The
benchmark tables in this repo use 512 samples x 2048 tokens of C4 with seed 42.

Example:
    python scripts/quantize_gptq.py \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --bits 4 --group-size 64 --desc-act \
        --output-dir models/llama31-8b-gptq-4bit-g64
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

logger = logging.getLogger("quantize_gptq")
LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

CALIB_SOURCES = ("c4", "wikitext2", "file")


def load_calibration_texts(source: str, calib_file: Optional[Path],
                           n_samples: int, seed: int) -> list[str]:
    """Returns raw text passages for calibration, before tokenization."""
    rng = random.Random(seed)

    if source == "file":
        if calib_file is None or not calib_file.is_file():
            raise FileNotFoundError(f"--calib-file not found: {calib_file}")
        texts: list[str] = []
        if calib_file.suffix == ".jsonl":
            for line in calib_file.read_text().splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if "text" not in record:
                    raise ValueError("JSONL calibration records need a 'text' field")
                texts.append(record["text"])
        else:
            # plain text: split on blank lines into passages
            texts = [p.strip() for p in calib_file.read_text().split("\n\n")
                     if len(p.strip()) > 200]
        if len(texts) < n_samples:
            raise ValueError(
                f"calibration file has {len(texts)} usable passages, "
                f"need {n_samples}")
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


def tokenize_calibration(tokenizer, texts: list[str],
                         seq_len: int) -> list[dict[str, torch.Tensor]]:
    """Tokenizes passages into fixed-length examples in AutoGPTQ's format."""
    examples = []
    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=seq_len)
        if enc.input_ids.shape[1] < seq_len // 4:
            continue  # too short to be useful calibration signal
        examples.append({
            "input_ids": enc.input_ids,
            "attention_mask": enc.attention_mask,
        })
    if not examples:
        raise ValueError("no calibration examples survived tokenization")
    logger.info("prepared %d calibration examples (seq_len<=%d)",
                len(examples), seq_len)
    return examples


def quantize(args: argparse.Namespace) -> None:
    from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPTQ quantization")

    quantize_config = BaseQuantizeConfig(
        bits=args.bits,
        group_size=args.group_size,
        desc_act=args.desc_act,
        damp_percent=args.damp_percent,
        sym=True,
        true_sequential=True,
        model_file_base_name="model",
    )
    logger.info("quantize config: %s", quantize_config.to_dict())

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True,
                                              trust_remote_code=args.trust_remote_code)
    texts = load_calibration_texts(args.calib_source, args.calib_file,
                                   args.n_samples, args.seed)
    examples = tokenize_calibration(tokenizer, texts, args.seq_len)

    logger.info("loading %s (fp16) ...", args.model)
    model = AutoGPTQForCausalLM.from_pretrained(
        args.model,
        quantize_config,
        torch_dtype=torch.float16,
        trust_remote_code=args.trust_remote_code,
    )

    logger.info("quantizing to %d-bit, group_size=%d, desc_act=%s ...",
                args.bits, args.group_size, args.desc_act)
    start = time.monotonic()
    model.quantize(examples, batch_size=args.calib_batch_size,
                   cache_examples_on_gpu=not args.low_vram)
    elapsed = time.monotonic() - start
    logger.info("quantization finished in %.1f min", elapsed / 60)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(out_dir), use_safetensors=True)
    tokenizer.save_pretrained(str(out_dir))

    manifest = {
        "source_model": args.model,
        "method": "gptq",
        "bits": args.bits,
        "group_size": args.group_size,
        "desc_act": args.desc_act,
        "damp_percent": args.damp_percent,
        "calibration": {
            "source": args.calib_source,
            "n_samples": args.n_samples,
            "seq_len": args.seq_len,
            "seed": args.seed,
        },
        "quantization_time_s": round(elapsed, 1),
        "autogptq_version": _pkg_version("auto_gptq"),
        "torch_version": torch.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out_dir / "quantization_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    logger.info("saved quantized model + manifest to %s", out_dir)


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name.replace("_", "-"))
    except Exception:
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True,
                        help="HF model id or local checkpoint directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bits", type=int, default=4, choices=(2, 3, 4, 8))
    parser.add_argument("--group-size", type=int, default=128,
                        help="quantization group size; 64 trades VRAM for quality")
    parser.add_argument("--desc-act", action="store_true",
                        help="activation-order quantization (recommended)")
    parser.add_argument("--damp-percent", type=float, default=0.01)
    parser.add_argument("--calib-source", choices=CALIB_SOURCES, default="c4")
    parser.add_argument("--calib-file", type=Path, default=None,
                        help="local .txt/.jsonl calibration data (with --calib-source file)")
    parser.add_argument("--n-samples", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--calib-batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--low-vram", action="store_true",
                        help="keep calibration examples on CPU between layers")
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
