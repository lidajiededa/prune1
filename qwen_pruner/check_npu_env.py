from __future__ import annotations

import argparse
import importlib
import json
import os
from typing import Any


def main() -> None:
    args = parse_args()
    report: dict[str, Any] = {
        "python_ok": True,
        "checks": {},
        "status": "ok",
    }

    try:
        import torch

        report["torch_version"] = torch.__version__
        report["checks"]["torch_import"] = "ok"
    except Exception as exc:
        fail(report, "torch_import", exc)
        print_report(report)
        return

    try:
        import torch_npu  # noqa: F401

        report["checks"]["torch_npu_import"] = "ok"
    except Exception as exc:
        fail(report, "torch_npu_import", exc)
        print_report(report)
        return

    try:
        npu_available = hasattr(torch, "npu") and torch.npu.is_available()
        report["npu_available"] = bool(npu_available)
        report["npu_device_count"] = int(torch.npu.device_count()) if npu_available else 0
        if not npu_available:
            raise RuntimeError("torch.npu.is_available() is false.")
        torch.npu.set_device(args.local_rank)
        x = torch.ones((2, 2), device=f"npu:{args.local_rank}", dtype=torch.float32)
        y = (x @ x).cpu()
        report["npu_matmul_sum"] = float(y.sum().item())
        report["checks"]["npu_basic_tensor"] = "ok"
    except Exception as exc:
        fail(report, "npu_basic_tensor", exc)

    for module_name in ("transformers", "accelerate", "safetensors"):
        check_module(report, module_name)
    if args.check_vllm:
        check_module(report, "vllm")

    if args.check_distributed:
        try:
            import torch.distributed as dist

            rank = int(os.environ.get("RANK", "0"))
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
            if world_size > 1:
                dist.init_process_group(backend="hccl")
            else:
                os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
                os.environ.setdefault("MASTER_PORT", "29500")
                dist.init_process_group(backend="hccl", rank=0, world_size=1)
            dist.barrier()
            report["checks"]["hccl_process_group"] = "ok"
            report["distributed"] = {"rank": rank, "world_size": world_size}
            dist.destroy_process_group()
        except Exception as exc:
            fail(report, "hccl_process_group", exc)

    print_report(report)


def check_module(report: dict[str, Any], module_name: str) -> None:
    try:
        module = importlib.import_module(module_name)
        version = getattr(module, "__version__", "unknown")
        report["checks"][f"{module_name}_import"] = "ok"
        report[f"{module_name}_version"] = version
    except Exception as exc:
        fail(report, f"{module_name}_import", exc)


def fail(report: dict[str, Any], key: str, exc: Exception) -> None:
    report["checks"][key] = {"status": "failed", "error": repr(exc)}
    report["status"] = "failed"


def print_report(report: dict[str, Any]) -> None:
    print(json.dumps(report, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check Ascend NPU runtime dependencies for qwen-layer-pruner.")
    parser.add_argument("--local-rank", type=int, default=int(os.environ.get("LOCAL_RANK", "0")))
    parser.add_argument("--check-distributed", action="store_true")
    parser.add_argument("--check-vllm", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
