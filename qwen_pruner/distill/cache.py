from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class CacheMetadata:
    teacher_model: str
    tokenizer: str
    top_k: int
    seq_len: int
    temperature: float
    sample_count: int
    vocab_size: int


def write_metadata(cache_dir: Path, metadata: CacheMetadata) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "metadata.json").write_text(
        json.dumps(asdict(metadata), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def read_metadata(cache_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(cache_dir) / "metadata.json").read_text(encoding="utf-8"))


class TopKDistillDataset(Dataset[dict[str, torch.Tensor]]):
    """Lazy dataset over .pt samples emitted by build_topk_cache."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.files = sorted((self.cache_dir / "samples").glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No .pt distillation samples found under {self.cache_dir / 'samples'}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return torch.load(self.files[index], map_location="cpu")


def iter_cache_files(cache_dir: str | Path) -> Iterator[Path]:
    yield from sorted((Path(cache_dir) / "samples").glob("*.pt"))


class TopKCollator:
    def __call__(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        input_ids = torch.stack([item["input_ids"] for item in batch])
        attention_mask = torch.stack([item["attention_mask"] for item in batch])
        labels = torch.stack([item["labels"] for item in batch])
        topk_indices = torch.stack([item["topk_indices"] for item in batch])
        topk_logits = torch.stack([item["topk_logits"] for item in batch])
        kd_mask = torch.stack([item["kd_mask"] for item in batch])
        return {
            "input_ids": input_ids.long(),
            "attention_mask": attention_mask.long(),
            "labels": labels.long(),
            "topk_indices": topk_indices.long(),
            "topk_logits": topk_logits.float(),
            "kd_mask": kd_mask.bool(),
        }
