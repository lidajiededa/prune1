from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import batch_texts, iter_hf_records, iter_local_records
from .modeling import find_decoder_layers, prune_decoder_layers, temporary_pruned_decoder_layers
from .scoring import accumulate_layer_distances, accumulate_span_distances, average_scores
from .selection import SpanScore, choose_block_influence_layers, choose_contiguous_span
from .validate_pruned_model import validate_pruned_model_dir


def main() -> None:
    args = parse_args()
    validate_args(args)
    device = prepare_device(args.device)
    dtype = parse_dtype(args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation
    if args.device_map:
        load_kwargs["device_map"] = args.device_map
    if args.offload_folder:
        load_kwargs["offload_folder"] = args.offload_folder

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()
    if not args.device_map:
        model.to(device)

    _, _, layers = find_decoder_layers(model)
    num_layers = len(layers)
    if args.layers_to_remove:
        layers_to_remove = parse_layer_list(args.layers_to_remove)
        scores_payload: dict[str, Any] = {"method": "manual", "scores": None}
    elif args.method in {"contiguous", "block_influence"}:
        layer_distances, span_distances = score_model(model, tokenizer, args, num_layers)
        if args.method == "contiguous":
            span = choose_contiguous_span(
                span_distances,
                args.prune_count,
                protect_first=args.protect_first,
                protect_last=args.protect_last,
            )
            layers_to_remove = span.layers
        else:
            layers_to_remove = choose_block_influence_layers(
                layer_distances,
                args.prune_count,
                protect_first=args.protect_first,
                protect_last=args.protect_last,
            )
        scores_payload = {
            "method": args.method,
            "layer_distances": layer_distances,
            "span_distances": span_distances,
        }
    else:
        objective_scores = score_objective_spans(model, tokenizer, args, num_layers)
        best = choose_objective_span(
            objective_scores,
            args.prune_count,
            protect_first=args.protect_first,
            protect_last=args.protect_last,
        )
        layers_to_remove = best.layers
        scores_payload = {
            "method": args.method,
            "span_objective_scores": objective_scores,
            "best_span": {
                "start": best.start,
                "end": best.end,
                "distance": best.distance,
            },
        }

    print(f"Selected layers to remove: {layers_to_remove}")
    if args.dry_run:
        print("Dry run requested; model was not modified or saved.")
        return

    result = prune_decoder_layers(model, layers_to_remove)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True, max_shard_size=args.max_shard_size)
    if args.save_tokenizer:
        tokenizer.save_pretrained(output_dir)
    validation = validate_pruned_model_dir(output_dir)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_model": args.model,
        "output_dir": str(output_dir),
        "num_layers_before": result.num_layers_before,
        "num_layers_after": result.num_layers_after,
        "removed_layers": result.removed_layers,
        "kept_layers": result.kept_layers,
        "params_before": result.params_before,
        "params_after": result.params_after,
        "parameter_reduction": 1.0 - (result.params_after / result.params_before),
        "validation": {
            "status": validation.status,
            "num_hidden_layers": validation.num_hidden_layers,
            "weight_layer_id_min": min(validation.layer_ids_in_weights),
            "weight_layer_id_max": max(validation.layer_ids_in_weights),
            "weight_layer_count": len(validation.layer_ids_in_weights),
        },
        **scores_payload,
    }
    (output_dir / "prune_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def score_model(model: torch.nn.Module, tokenizer: Any, args: argparse.Namespace, num_layers: int) -> tuple[list[float], list[float]]:
    layer_sums = torch.zeros(num_layers, dtype=torch.float64)
    layer_counts = torch.zeros(num_layers, dtype=torch.float64)
    span_sums = torch.zeros(num_layers, dtype=torch.float64)
    span_counts = torch.zeros(num_layers, dtype=torch.float64)

    if args.calibration_file:
        records = iter_local_records(args.calibration_file)
    elif args.dataset:
        records = iter_hf_records(args.dataset, args.dataset_split)
    else:
        raise ValueError("Provide either --calibration-file or --dataset unless --layers-to-remove is used.")

    input_device = input_embedding_device(model)
    total = max(1, (args.max_samples + args.batch_size - 1) // args.batch_size)
    batches = batch_texts(records, tokenizer, args.max_samples, args.batch_size, not args.no_chat_template)

    with torch.inference_mode():
        for texts in tqdm(batches, total=total, desc="Scoring calibration batches"):
            encoded = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=args.seq_len,
                return_tensors="pt",
            )
            encoded = {key: value.to(input_device) for key, value in encoded.items()}
            outputs = model(
                **encoded,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            attention_mask = encoded.get("attention_mask")
            accumulate_layer_distances(outputs.hidden_states, attention_mask, layer_sums, layer_counts)
            if args.method == "contiguous":
                accumulate_span_distances(
                    outputs.hidden_states,
                    attention_mask,
                    args.prune_count,
                    args.protect_first,
                    args.protect_last,
                    span_sums,
                    span_counts,
                )
            del outputs

    return average_scores(layer_sums, layer_counts), average_scores(span_sums, span_counts)


def score_objective_spans(model: torch.nn.Module, tokenizer: Any, args: argparse.Namespace, num_layers: int) -> list[float]:
    texts = load_calibration_texts(tokenizer, args)
    if not texts:
        raise ValueError("No non-empty calibration texts were loaded.")
    teacher_batches = None
    if args.method == "kl_delta_span":
        teacher_batches = build_teacher_topk_batches(model, tokenizer, texts, args)

    last_start = num_layers - args.protect_last - args.prune_count
    if last_start < args.protect_first:
        raise ValueError("No contiguous span is eligible for the requested prune_count/protection settings.")

    span_scores = [float("inf")] * num_layers
    starts = list(range(args.protect_first, last_start + 1))
    for start in tqdm(starts, desc=f"Scoring {args.method} candidates"):
        layers_to_remove = list(range(start, start + args.prune_count))
        with temporary_pruned_decoder_layers(model, layers_to_remove):
            if args.method == "loss_delta_span":
                span_scores[start] = average_candidate_ce(model, tokenizer, texts, args)
            elif args.method == "kl_delta_span":
                if teacher_batches is None:
                    raise RuntimeError("Teacher top-k batches were not prepared.")
                span_scores[start] = average_candidate_topk_kl_with_teacher(model, teacher_batches, args)
            else:
                raise ValueError(f"Unsupported objective method: {args.method}")
    return span_scores


def load_calibration_texts(tokenizer: Any, args: argparse.Namespace) -> list[str]:
    if args.calibration_file:
        records = iter_local_records(args.calibration_file)
    elif args.dataset:
        records = iter_hf_records(args.dataset, args.dataset_split)
    else:
        raise ValueError("Provide either --calibration-file or --dataset unless --layers-to-remove is used.")

    texts: list[str] = []
    for batch in batch_texts(records, tokenizer, args.max_samples, args.batch_size, not args.no_chat_template):
        texts.extend(batch)
    return texts


def choose_objective_span(
    span_scores: list[float],
    prune_count: int,
    protect_first: int,
    protect_last: int,
) -> SpanScore:
    last_start = len(span_scores) - protect_last - prune_count
    candidates = [
        SpanScore(start=start, end=start + prune_count - 1, distance=span_scores[start])
        for start in range(protect_first, last_start + 1)
    ]
    return min(candidates, key=lambda item: (item.distance, item.start))


def average_candidate_ce(model: torch.nn.Module, tokenizer: Any, texts: list[str], args: argparse.Namespace) -> float:
    total_loss = 0.0
    total_tokens = 0
    input_device = input_embedding_device(model)
    with torch.inference_mode():
        for batch in text_batches(texts, args.batch_size):
            encoded = encode_texts(tokenizer, batch, args.seq_len, input_device)
            labels = encoded["input_ids"].clone()
            labels[encoded["attention_mask"] == 0] = -100
            logits = model(**encoded, use_cache=False, return_dict=True).logits
            loss_sum, token_count = summed_cross_entropy(logits, labels, args.loss_chunk_size)
            total_loss += float(loss_sum.detach().cpu())
            total_tokens += int(token_count.detach().cpu())
    return total_loss / max(total_tokens, 1)


def average_candidate_topk_kl_with_teacher(
    student_model: torch.nn.Module,
    teacher_batches: list[dict[str, torch.Tensor]],
    args: argparse.Namespace,
) -> float:
    total_loss = 0.0
    total_tokens = 0
    input_device = input_embedding_device(student_model)
    with torch.inference_mode():
        for teacher_batch in teacher_batches:
            encoded = {
                "input_ids": teacher_batch["input_ids"].to(input_device),
                "attention_mask": teacher_batch["attention_mask"].to(input_device),
            }
            labels = teacher_batch["labels"].to(input_device)
            logits = student_model(**encoded, use_cache=False, return_dict=True).logits[:, :-1, :]
            topk_indices = teacher_batch["topk_indices"].to(input_device)
            topk_logits = teacher_batch["topk_logits"].to(input_device)
            valid = labels[:, 1:] != -100
            for start in range(0, logits.shape[1], args.loss_chunk_size):
                end = min(start + args.loss_chunk_size, logits.shape[1])
                student_log_probs = F.log_softmax(
                    logits[:, start:end, :].float() / args.selection_temperature,
                    dim=-1,
                )
                gathered = torch.gather(student_log_probs, -1, topk_indices[:, start:end, :])
                teacher_probs = F.softmax(topk_logits[:, start:end, :].float() / args.selection_temperature, dim=-1)
                token_loss = -(teacher_probs * gathered).sum(dim=-1) * (
                    args.selection_temperature * args.selection_temperature
                )
                valid_chunk = valid[:, start:end]
                total_loss += float((token_loss * valid_chunk).sum().detach().cpu())
                total_tokens += int(valid_chunk.sum().detach().cpu())
    return total_loss / max(total_tokens, 1)


def build_teacher_topk_batches(model: torch.nn.Module, tokenizer: Any, texts: list[str], args: argparse.Namespace) -> list[dict[str, torch.Tensor]]:
    teacher_batches: list[dict[str, torch.Tensor]] = []
    input_device = input_embedding_device(model)
    with torch.inference_mode():
        for batch in tqdm(list(text_batches(texts, args.batch_size)), desc="Caching teacher top-k for span scoring"):
            encoded = encode_texts(tokenizer, batch, args.seq_len, input_device)
            labels = encoded["input_ids"].clone()
            labels[encoded["attention_mask"] == 0] = -100
            logits = model(**encoded, use_cache=False, return_dict=True).logits[:, :-1, :]
            top_k = min(args.selection_top_k, logits.shape[-1])
            topk = torch.topk(logits, k=top_k, dim=-1)
            teacher_batches.append(
                {
                    "input_ids": encoded["input_ids"].cpu(),
                    "attention_mask": encoded["attention_mask"].cpu(),
                    "labels": labels.cpu(),
                    "topk_indices": topk.indices.cpu(),
                    "topk_logits": topk.values.float().cpu(),
                }
            )
    return teacher_batches


def text_batches(texts: list[str], batch_size: int):
    for start in range(0, len(texts), batch_size):
        yield texts[start : start + batch_size]


def encode_texts(tokenizer: Any, texts: list[str], seq_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=seq_len,
        return_tensors="pt",
    )
    return {key: value.to(device) for key, value in encoded.items()}


def summed_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, chunk_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    total = logits.new_zeros((), dtype=torch.float32)
    count = torch.zeros((), dtype=torch.long, device=logits.device)
    for start in range(0, shifted_logits.shape[1], chunk_size):
        end = min(start + chunk_size, shifted_logits.shape[1])
        logits_chunk = shifted_logits[:, start:end, :].float()
        labels_chunk = shifted_labels[:, start:end]
        losses = F.cross_entropy(
            logits_chunk.reshape(-1, logits_chunk.shape[-1]),
            labels_chunk.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape_as(labels_chunk)
        valid = labels_chunk != -100
        total = total + (losses * valid).sum()
        count = count + valid.sum()
    return total, count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Structured decoder-layer pruning for Qwen3 dense/MoE models.")
    parser.add_argument("--model", required=True, help="HF model id or local model directory.")
    parser.add_argument("--output", required=True, help="Directory to save the pruned model.")
    parser.add_argument("--calibration-file", help="Local JSONL/JSON/CSV/TXT calibration data.")
    parser.add_argument("--dataset", help="Optional Hugging Face dataset name for calibration.")
    parser.add_argument("--dataset-split", default="train", help="Dataset split when --dataset is used.")
    parser.add_argument(
        "--method",
        choices=["contiguous", "block_influence", "loss_delta_span", "kl_delta_span"],
        default="contiguous",
    )
    parser.add_argument("--prune-count", type=int, default=4, help="Number of decoder layers to remove.")
    parser.add_argument("--layers-to-remove", help="Comma separated explicit layer ids; skips calibration scoring.")
    parser.add_argument("--protect-first", type=int, default=1, help="Never prune this many first layers.")
    parser.add_argument("--protect-last", type=int, default=1, help="Never prune this many last layers.")
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--selection-top-k", type=int, default=64, help="Teacher top-k size for --method kl_delta_span.")
    parser.add_argument("--selection-temperature", type=float, default=2.0, help="Temperature for --method kl_delta_span.")
    parser.add_argument("--loss-chunk-size", type=int, default=128, help="Token chunk size for objective-based span scoring.")
    parser.add_argument("--device", choices=["auto", "npu", "cuda", "cpu"], default="auto")
    parser.add_argument("--device-map", help="Pass through to transformers, e.g. auto or balanced.")
    parser.add_argument("--offload-folder", help="Folder for accelerate CPU/disk offload.")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--attn-implementation", help="Optional transformers attention implementation.")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--save-tokenizer", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-shard-size", default="4GB")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.prune_count <= 0:
        raise ValueError("--prune-count must be positive.")
    if args.max_samples <= 0:
        raise ValueError("--max-samples must be positive.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.seq_len < 2:
        raise ValueError("--seq-len must be at least 2.")
    if args.selection_top_k <= 0:
        raise ValueError("--selection-top-k must be positive.")
    if args.selection_temperature <= 0:
        raise ValueError("--selection-temperature must be positive.")
    if args.loss_chunk_size <= 0:
        raise ValueError("--loss-chunk-size must be positive.")


def prepare_device(requested: str) -> torch.device:
    if requested in {"auto", "npu"}:
        try:
            import torch_npu  # noqa: F401

            if hasattr(torch, "npu") and torch.npu.is_available():
                return torch.device("npu:0")
        except Exception:
            if requested == "npu":
                raise
    if requested in {"auto", "cuda"} and torch.cuda.is_available():
        return torch.device("cuda:0")
    if requested == "npu":
        raise RuntimeError("NPU was requested, but torch_npu/torch.npu is not available.")
    if requested == "cuda":
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    return torch.device("cpu")


def parse_dtype(name: str) -> torch.dtype | str:
    if name == "auto":
        return "auto"
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def input_embedding_device(model: torch.nn.Module) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def parse_layer_list(value: str) -> list[int]:
    return sorted({int(item.strip()) for item in value.split(",") if item.strip()})


if __name__ == "__main__":
    main()
