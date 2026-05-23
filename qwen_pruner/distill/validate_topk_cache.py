from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from qwen_pruner.distill.cache import read_metadata


def main() -> None:
    args = parse_args()
    cache_dir = Path(args.cache_dir)
    metadata = read_metadata(cache_dir)
    files = sorted((cache_dir / "samples").glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"No cache samples found under {cache_dir / 'samples'}")

    expected_seq_len = int(metadata["seq_len"])
    expected_top_k = int(metadata["top_k"])
    expected_count = int(metadata["sample_count"])
    vocab_size = int(metadata["vocab_size"])
    if expected_count != len(files):
        raise ValueError(f"metadata sample_count={expected_count}, but found {len(files)} .pt files.")

    check_files = files if args.max_files < 0 else files[: args.max_files]
    for file in check_files:
        sample = torch.load(file, map_location="cpu")
        assert_shape(file, "input_ids", sample["input_ids"].shape, (expected_seq_len,))
        assert_shape(file, "attention_mask", sample["attention_mask"].shape, (expected_seq_len,))
        assert_shape(file, "labels", sample["labels"].shape, (expected_seq_len,))
        assert_shape(file, "kd_mask", sample["kd_mask"].shape, (expected_seq_len - 1,))
        assert_shape(file, "topk_indices", sample["topk_indices"].shape, (expected_seq_len - 1, expected_top_k))
        assert_shape(file, "topk_logits", sample["topk_logits"].shape, (expected_seq_len - 1, expected_top_k))
        if sample["topk_indices"].numel() > 0:
            min_index = int(sample["topk_indices"].min().item())
            max_index = int(sample["topk_indices"].max().item())
            if min_index < 0 or max_index >= vocab_size:
                raise ValueError(f"{file}: topk index range [{min_index}, {max_index}] outside vocab_size={vocab_size}")

    report = {
        "cache_dir": str(cache_dir),
        "sample_count": len(files),
        "checked_files": len(check_files),
        "seq_len": expected_seq_len,
        "top_k": expected_top_k,
        "vocab_size": vocab_size,
        "status": "ok",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


def assert_shape(file: Path, name: str, actual: torch.Size, expected: tuple[int, ...]) -> None:
    if tuple(actual) != expected:
        raise ValueError(f"{file}: {name} shape {tuple(actual)} != expected {expected}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a top-k KD cache before distillation training.")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--max-files", type=int, default=128, help="Number of files to inspect; -1 checks all files.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
