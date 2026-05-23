from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from qwen_pruner.distill.cache import CacheMetadata, write_metadata


def main() -> None:
    args = parse_args()
    cache_dir = Path(args.cache_dir)
    samples_dir = cache_dir / "samples"
    sample_count = len(list(samples_dir.glob("*.pt")))
    if sample_count == 0:
        raise FileNotFoundError(f"No .pt cache samples found under {samples_dir}")

    tokenizer_name = args.tokenizer or args.teacher_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=args.trust_remote_code)
    metadata = CacheMetadata(
        teacher_model=args.teacher_model,
        tokenizer=tokenizer_name,
        top_k=args.top_k,
        seq_len=args.seq_len,
        temperature=args.temperature,
        sample_count=sample_count,
        vocab_size=len(tokenizer),
    )
    write_metadata(cache_dir, metadata)

    shard_reports = []
    for report_path in sorted(cache_dir.glob("shard_*.json")):
        shard_reports.append(json.loads(report_path.read_text(encoding="utf-8")))
    summary = {
        "metadata": metadata.__dict__,
        "shards": shard_reports,
    }
    (cache_dir / "cache_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize metadata for a parallel top-k KD cache.")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--teacher-model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--seq-len", type=int, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
