from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Iterator


def iter_local_records(path: str | Path) -> Iterator[Any]:
    """Yield JSON/JSONL/CSV/TXT records from a local calibration file."""

    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".jsonl":
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return

    if suffix == ".json":
        with source.open("r", encoding="utf-8") as handle:
            obj = json.load(handle)
        if isinstance(obj, list):
            yield from obj
        else:
            yield obj
        return

    if suffix == ".csv":
        with source.open("r", encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle)
        return

    if suffix in {".txt", ".md"}:
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield line
        return

    raise ValueError(f"Unsupported calibration file type: {source.suffix}")


def iter_hf_records(dataset_name: str, split: str) -> Iterator[Any]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install qwen-layer-pruner[data] to read Hugging Face datasets.") from exc

    dataset = load_dataset(dataset_name, split=split)
    yield from dataset


def record_to_text(record: Any, tokenizer: Any, use_chat_template: bool = True) -> str:
    """Convert common SFT/calibration record shapes into plain model input text."""

    if isinstance(record, str):
        return record

    if not isinstance(record, dict):
        return str(record)

    messages = record.get("messages") or record.get("conversation") or record.get("conversations")
    if messages:
        normalized = _normalize_messages(messages)
        if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(
                normalized,
                tokenize=False,
                add_generation_prompt=False,
            )
        return "\n".join(f"{item.get('role', 'user')}: {item.get('content', '')}" for item in normalized)

    for key in ("text", "content", "prompt", "instruction", "query", "question"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            output = record.get("response") or record.get("answer") or record.get("output")
            return value if not output else f"{value}\n{output}"

    return json.dumps(record, ensure_ascii=False)


def batch_texts(
    records: Iterable[Any],
    tokenizer: Any,
    max_samples: int,
    batch_size: int,
    use_chat_template: bool,
) -> Iterator[list[str]]:
    batch: list[str] = []
    for index, record in enumerate(records):
        if index >= max_samples:
            break
        text = record_to_text(record, tokenizer, use_chat_template=use_chat_template).strip()
        if not text:
            continue
        batch.append(text)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _normalize_messages(messages: Any) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for message in messages:
        if isinstance(message, dict):
            role = message.get("role") or message.get("from") or "user"
            content = message.get("content") or message.get("value") or ""
        else:
            role = "user"
            content = str(message)
        if role == "human":
            role = "user"
        elif role == "gpt":
            role = "assistant"
        normalized.append({"role": str(role), "content": str(content)})
    return normalized
