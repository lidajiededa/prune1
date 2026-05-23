from __future__ import annotations

import argparse
import functools
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.fsdp import CPUOffload, FullStateDictConfig, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import LocalStateDictConfig, StateDictType
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from qwen_pruner.distill.cache import TopKCollator, TopKDistillDataset, read_metadata
from qwen_pruner.distill.losses import distillation_loss
from qwen_pruner.modeling import find_decoder_layers


def main() -> None:
    args = parse_args()
    dist_state = init_distributed(args.device)
    rank = dist_state["rank"]
    local_rank = dist_state["local_rank"]
    world_size = dist_state["world_size"]
    device = dist_state["device"]

    metadata = read_metadata(args.cache_dir)
    tokenizer_name = args.tokenizer or args.student_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = parse_dtype(args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.student_model,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.train_mode == "full":
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    elif args.train_mode == "lora":
        model = apply_lora(model, args)
    else:
        raise ValueError(f"Unsupported train mode: {args.train_mode}")

    _, _, layers = find_decoder_layers(model)
    layer_cls = {layers[0].__class__}
    wrap_policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls=layer_cls)
    model = FSDP(
        model,
        auto_wrap_policy=wrap_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(param_dtype=dtype, reduce_dtype=dtype, buffer_dtype=dtype),
        device_id=device,
        cpu_offload=CPUOffload(offload_params=args.cpu_offload),
        use_orig_params=True,
        limit_all_gathers=True,
    )
    model.train()

    dataset = TopKDistillDataset(args.cache_dir)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.per_device_batch_size,
        sampler=sampler,
        collate_fn=TopKCollator(),
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = max(1, math.ceil(len(loader) / args.gradient_accumulation_steps))
    total_steps = args.max_steps if args.max_steps > 0 else updates_per_epoch * args.num_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    global_step = 0
    output_dir = Path(args.output_dir)
    effective_global_batch = world_size * args.per_device_batch_size * args.gradient_accumulation_steps
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "distill_config.json").write_text(
            json.dumps(
                vars(args)
                | {
                    "cache_metadata": metadata,
                    "distributed": {
                        "world_size": world_size,
                        "local_rank": local_rank,
                        "effective_global_batch": effective_global_batch,
                    },
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(
            f"Distributed training: world_size={world_size}, "
            f"per_device_batch_size={args.per_device_batch_size}, "
            f"gradient_accumulation_steps={args.gradient_accumulation_steps}, "
            f"effective_global_batch={effective_global_batch}",
            flush=True,
        )

    progress = tqdm(total=total_steps, disable=rank != 0, desc="Distilling student")
    for epoch in range(args.num_epochs):
        sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        accum_steps = 0
        for step, batch in enumerate(loader):
            batch = move_batch(batch, device)
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
                return_dict=True,
            )
            loss, metrics = distillation_loss(
                outputs.logits,
                batch["labels"],
                batch["topk_indices"],
                batch["topk_logits"],
                batch["kd_mask"],
                temperature=args.temperature,
                ce_weight=args.ce_weight,
                kd_weight=args.kd_weight,
                chunk_size=args.loss_chunk_size,
            )
            (loss / args.gradient_accumulation_steps).backward()
            accum_steps += 1

            if accum_steps == args.gradient_accumulation_steps:
                if args.max_grad_norm > 0:
                    model.clip_grad_norm_(args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_steps = 0
                global_step += 1
                if rank == 0:
                    progress.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}", kd=f"{metrics['kd_loss']:.4f}")
                    progress.update(1)
                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    save_checkpoint(model, tokenizer, output_dir / f"step-{global_step}", rank, args.save_hf_model)
                if global_step >= total_steps:
                    break
        if accum_steps > 0 and global_step < total_steps:
            if args.max_grad_norm > 0:
                model.clip_grad_norm_(args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if rank == 0:
                progress.update(1)
            if args.save_steps > 0 and global_step % args.save_steps == 0:
                save_checkpoint(model, tokenizer, output_dir / f"step-{global_step}", rank, args.save_hf_model)
        if args.save_each_epoch:
            save_checkpoint(model, tokenizer, output_dir / f"epoch-{epoch + 1}", rank, args.save_hf_model)
        if global_step >= total_steps:
            break

    progress.close()
    save_checkpoint(model, tokenizer, output_dir / "final", rank, args.save_hf_model)
    dist.barrier()
    dist.destroy_process_group()


def apply_lora(model: torch.nn.Module, args: argparse.Namespace) -> torch.nn.Module:
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError("Install peft to use --train-mode lora.") from exc

    target_modules: str | list[str]
    if args.lora_target_modules == "all-linear":
        target_modules = "all-linear"
    else:
        target_modules = [item.strip() for item in args.lora_target_modules.split(",") if item.strip()]
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    return get_peft_model(model, config)


def save_checkpoint(model: FSDP, tokenizer: Any, output_dir: Path, rank: int, save_hf_model: bool) -> None:
    if save_hf_model:
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
            state_dict = model.state_dict()
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            model.module.save_pretrained(output_dir, state_dict=state_dict, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = LocalStateDictConfig(offload_to_cpu=True)
    with FSDP.state_dict_type(model, StateDictType.LOCAL_STATE_DICT, cfg):
        state_dict = model.state_dict()
    torch.save(state_dict, output_dir / f"rank{rank:05d}.pt")
    if rank == 0:
        tokenizer.save_pretrained(output_dir)
        model.module.config.save_pretrained(output_dir)
        (output_dir / "README.md").write_text(
            "This is an FSDP local-sharded full-finetune checkpoint. "
            "Use --save-hf-model for rank0 full-state export when CPU memory is sufficient.\n",
            encoding="utf-8",
        )


def init_distributed(device_request: str) -> dict[str, Any]:
    maybe_import_torch_npu(device_request)
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if device_request in {"auto", "npu"} and hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.set_device(local_rank)
        device = torch.device(f"npu:{local_rank}")
        backend = "hccl"
    elif device_request in {"auto", "cuda"} and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    if world_size > 1:
        dist.init_process_group(backend=backend)
    else:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group(backend=backend, rank=0, world_size=1)

    return {"rank": rank, "local_rank": local_rank, "world_size": world_size, "device": device}


def maybe_import_torch_npu(device: str) -> None:
    if device in {"auto", "npu"}:
        try:
            import torch_npu  # noqa: F401
        except Exception:
            if device == "npu":
                raise


def parse_dtype(name: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=False) for key, value in batch.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FSDP top-k knowledge distillation for pruned Qwen models.")
    parser.add_argument("--student-model", required=True, help="Pruned student model directory.")
    parser.add_argument("--cache-dir", required=True, help="Top-k cache directory from qwen-build-kd-cache.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tokenizer", help="Tokenizer path; defaults to student model.")
    parser.add_argument("--train-mode", choices=["full", "lora"], default="full")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", default="all-linear")
    parser.add_argument("--num-epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--ce-weight", type=float, default=0.2)
    parser.add_argument("--kd-weight", type=float, default=0.8)
    parser.add_argument("--loss-chunk-size", type=int, default=128)
    parser.add_argument("--cpu-offload", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", choices=["auto", "npu", "cuda", "cpu"], default="auto")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--save-each-epoch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-hf-model", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
