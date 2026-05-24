from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from qwen_pruner.data import iter_hf_records, iter_local_records, record_to_text
from qwen_pruner.distill.cache import CacheMetadata, write_metadata


def main() -> None:
    args = parse_args()
    validate_args(args)
    output_dir = Path(args.output)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.top_k <= 0 or args.top_k > len(tokenizer):
        raise ValueError(f"--top-k must be in [1, {len(tokenizer)}], got {args.top_k}.")

    llm, sampling_params = build_vllm_engine(args)
    records = iter_local_records(args.data_file) if args.data_file else iter_hf_records(args.dataset, args.dataset_split)

    count = 0
    progress_total = None
    if args.max_samples > 0:
        progress_total = (args.max_samples + args.rank_count - 1 - args.rank_index) // args.rank_count
    progress = tqdm(total=progress_total, desc=f"Building vLLM teacher cache shard {args.rank_index}/{args.rank_count}")

    batch_prompts: list[dict[str, Any]] = []
    batch_samples: list[dict[str, torch.Tensor | str]] = []
    batch_record_indices: list[int] = []
    for record_index, record in enumerate(records):
        if args.max_samples > 0 and record_index >= args.max_samples:
            break
        if args.rank_count > 1 and (record_index % args.rank_count) != args.rank_index:
            continue

        text = record_to_text(record, tokenizer, use_chat_template=not args.no_chat_template).strip()
        if not text:
            continue
        prepared = prepare_sample(record, text, tokenizer, args.seq_len)
        batch_prompts.append({"prompt_token_ids": prepared["input_ids"].tolist()})
        batch_samples.append(prepared)
        batch_record_indices.append(record_index)

        if len(batch_prompts) == args.batch_size:
            written = flush_batch(llm, sampling_params, batch_prompts, batch_samples, batch_record_indices, samples_dir, args)
            count += written
            progress.update(written)
            batch_prompts, batch_samples, batch_record_indices = [], [], []

    if batch_prompts:
        written = flush_batch(llm, sampling_params, batch_prompts, batch_samples, batch_record_indices, samples_dir, args)
        count += written
        progress.update(written)
    progress.close()

    shard_report = {
        "teacher_model": args.teacher_model,
        "backend": "vllm",
        "rank_index": args.rank_index,
        "rank_count": args.rank_count,
        "written_samples": count,
        "max_samples": args.max_samples,
    }
    (output_dir / f"shard_{args.rank_index:02d}.json").write_text(
        json.dumps(shard_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if not args.skip_metadata:
        existing = len(list(samples_dir.glob("*.pt")))
        metadata = CacheMetadata(
            teacher_model=args.teacher_model,
            tokenizer=args.teacher_model,
            top_k=args.top_k,
            seq_len=args.seq_len,
            temperature=args.temperature,
            sample_count=existing,
            vocab_size=len(tokenizer),
        )
        write_metadata(output_dir, metadata)
        print(json.dumps(metadata.__dict__, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(shard_report, indent=2, ensure_ascii=False))


def build_vllm_engine(args: argparse.Namespace):
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise ImportError("Install vllm/vllm-ascend to use the vLLM cache builder.") from exc

    llm_kwargs: dict[str, Any] = {
        "model": args.teacher_model,
        "trust_remote_code": args.trust_remote_code,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "max_model_len": args.seq_len + 1,
    }
    if args.pipeline_parallel_size > 1:
        llm_kwargs["pipeline_parallel_size"] = args.pipeline_parallel_size
    if args.enforce_eager:
        llm_kwargs["enforce_eager"] = True

    llm = LLM(**llm_kwargs)
    sampling_params = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        prompt_logprobs=args.top_k,
        detokenize=False,
    )
    return llm, sampling_params


def prepare_sample(record: Any, text: str, tokenizer: Any, seq_len: int) -> dict[str, torch.Tensor | str]:
    encoded = tokenizer(
        text,
        max_length=seq_len,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"][0].to(torch.int32)
    attention_mask = encoded["attention_mask"][0].to(torch.uint8)
    labels = encoded["input_ids"][0].to(torch.int64)
    labels[encoded["attention_mask"][0] == 0] = -100
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "kd_mask": encoded["attention_mask"][0, :-1].to(torch.bool),
        "source": json.dumps(record, ensure_ascii=False)[:4096],
    }


def flush_batch(
    llm: Any,
    sampling_params: Any,
    prompts: list[dict[str, Any]],
    samples: list[dict[str, torch.Tensor | str]],
    record_indices: list[int],
    samples_dir: Path,
    args: argparse.Namespace,
) -> int:
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    for output, sample, record_index in zip(outputs, samples, record_indices):
        topk_indices, topk_logits = prompt_logprobs_to_tensors(
            output.prompt_logprobs,
            seq_len=args.seq_len,
            top_k=args.top_k,
        )
        saved = {
            **sample,
            "topk_indices": topk_indices,
            "topk_logits": topk_logits,
        }
        torch.save(saved, samples_dir / f"sample_{args.rank_index:02d}_{record_index:08d}.pt")
    return len(outputs)


def prompt_logprobs_to_tensors(prompt_logprobs: Any, seq_len: int, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.zeros((seq_len - 1, top_k), dtype=torch.int32)
    logits = torch.full((seq_len - 1, top_k), -10000.0, dtype=torch.float16)
    if prompt_logprobs is None:
        raise ValueError("vLLM output did not include prompt_logprobs.")

    for pred_pos in range(seq_len - 1):
        source_pos = pred_pos + 1
        if source_pos >= len(prompt_logprobs):
            break
        entries = normalize_logprob_entries(prompt_logprobs[source_pos])
        if not entries:
            continue
        entries.sort(key=lambda item: item[1], reverse=True)
        for col, (token_id, logprob) in enumerate(entries[:top_k]):
            indices[pred_pos, col] = int(token_id)
            logits[pred_pos, col] = float(logprob)
    return indices, logits


def normalize_logprob_entries(entry: Any) -> list[tuple[int, float]]:
    if entry is None:
        return []
    if isinstance(entry, dict):
        items = entry.items()
    else:
        items = enumerate(entry)

    normalized: list[tuple[int, float]] = []
    for token_id, value in items:
        if hasattr(value, "logprob"):
            logprob = value.logprob
        elif isinstance(value, dict) and "logprob" in value:
            logprob = value["logprob"]
        elif isinstance(value, (tuple, list)) and value:
            logprob = value[0]
        else:
            logprob = value
        normalized.append((int(token_id), float(logprob)))
    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build top-k teacher logprobs cache using vLLM/vLLM-Ascend.")
    parser.add_argument("--teacher-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-file")
    parser.add_argument("--dataset")
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", type=int, default=8)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--rank-index", type=int, default=0)
    parser.add_argument("--rank-count", type=int, default=1)
    parser.add_argument("--skip-metadata", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if bool(args.data_file) == bool(args.dataset):
        raise ValueError("Provide exactly one of --data-file or --dataset.")
    if args.rank_count <= 0:
        raise ValueError("--rank-count must be positive.")
    if args.rank_index < 0 or args.rank_index >= args.rank_count:
        raise ValueError("--rank-index must satisfy 0 <= rank_index < rank_count.")
    if args.max_samples == 0 or args.max_samples < -1:
        raise ValueError("--max-samples must be positive, or -1 for no limit.")
    if args.seq_len < 2:
        raise ValueError("--seq-len must be at least 2.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.tensor_parallel_size <= 0:
        raise ValueError("--tensor-parallel-size must be positive.")


if __name__ == "__main__":
    main()
