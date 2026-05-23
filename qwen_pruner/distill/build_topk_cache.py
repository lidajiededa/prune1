from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen_pruner.data import iter_hf_records, iter_local_records, record_to_text
from qwen_pruner.distill.cache import CacheMetadata, write_metadata


def main() -> None:
    args = parse_args()
    validate_args(args)
    maybe_import_torch_npu(args.device)
    dtype = parse_dtype(args.dtype)
    output_dir = Path(args.output)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.top_k <= 0 or args.top_k > len(tokenizer):
        raise ValueError(f"--top-k must be in [1, {len(tokenizer)}], got {args.top_k}.")

    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": args.trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    if args.device_map:
        load_kwargs["device_map"] = args.device_map
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation
    if args.offload_folder:
        load_kwargs["offload_folder"] = args.offload_folder

    teacher = AutoModelForCausalLM.from_pretrained(args.teacher_model, **load_kwargs)
    teacher.eval()
    if not args.device_map:
        teacher.to(resolve_device(args.device))

    records = iter_local_records(args.data_file) if args.data_file else iter_hf_records(args.dataset, args.dataset_split)
    count = 0
    progress_total = None
    if args.max_samples > 0:
        progress_total = (args.max_samples + args.rank_count - 1 - args.rank_index) // args.rank_count
    progress = tqdm(total=progress_total, desc=f"Building teacher top-k cache shard {args.rank_index}/{args.rank_count}")
    for record_index, record in enumerate(records):
        if args.max_samples > 0 and record_index >= args.max_samples:
            break
        if args.rank_count > 1 and (record_index % args.rank_count) != args.rank_index:
            continue
        text = record_to_text(record, tokenizer, use_chat_template=not args.no_chat_template).strip()
        if not text:
            continue

        encoded = tokenizer(
            text,
            max_length=args.seq_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        labels = encoded["input_ids"].clone()
        labels[encoded["attention_mask"] == 0] = -100
        if not args.train_on_inputs:
            raise NotImplementedError("--no-train-on-inputs requires response-mask data support.")

        input_device = input_embedding_device(teacher)
        encoded = {key: value.to(input_device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = teacher(**encoded, use_cache=False, return_dict=True).logits[0, :-1, :].float()
            topk = torch.topk(logits, k=args.top_k, dim=-1)

        sample = {
            "input_ids": encoded["input_ids"][0].cpu().to(torch.int32),
            "attention_mask": encoded["attention_mask"][0].cpu().to(torch.uint8),
            "labels": labels[0].cpu().to(torch.int64),
            "topk_indices": topk.indices.cpu().to(torch.int32),
            "topk_logits": topk.values.cpu().to(torch.float16),
            "kd_mask": encoded["attention_mask"][0, :-1].cpu().to(torch.bool),
            "source": json.dumps(record, ensure_ascii=False)[:4096],
        }
        torch.save(sample, samples_dir / f"sample_{args.rank_index:02d}_{record_index:08d}.pt")
        count += 1
        progress.update(1)
    progress.close()

    shard_report = {
        "teacher_model": args.teacher_model,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build compact top-k teacher logits for offline KD.")
    parser.add_argument("--teacher-model", required=True, help="Original unpruned teacher model path or HF id.")
    parser.add_argument("--output", required=True, help="Output cache directory.")
    parser.add_argument("--data-file", help="Local JSONL/JSON/CSV/TXT training data.")
    parser.add_argument("--dataset", help="Optional Hugging Face dataset name.")
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=1, help="Reserved; generation is intentionally sample-wise.")
    parser.add_argument("--device", choices=["auto", "npu", "cuda", "cpu"], default="auto")
    parser.add_argument("--device-map", default="auto", help="Use auto to shard 30B teacher across 8 NPUs.")
    parser.add_argument("--offload-folder")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--attn-implementation")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--train-on-inputs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rank-index", type=int, default=0, help="Manual data split index for parallel cache jobs.")
    parser.add_argument("--rank-count", type=int, default=1, help="Manual number of parallel cache jobs.")
    parser.add_argument("--skip-metadata", action="store_true", help="Do not write metadata.json; useful for parallel shards.")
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


def parse_dtype(name: str) -> torch.dtype | str:
    if name == "auto":
        return "auto"
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def maybe_import_torch_npu(device: str) -> None:
    if device in {"auto", "npu"}:
        try:
            import torch_npu  # noqa: F401
        except Exception:
            if device == "npu":
                raise


def resolve_device(device: str) -> torch.device:
    maybe_import_torch_npu(device)
    if device in {"auto", "npu"} and hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu:0")
    if device in {"auto", "cuda"} and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def input_embedding_device(model: torch.nn.Module) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


if __name__ == "__main__":
    main()
