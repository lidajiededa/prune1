from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from safetensors import safe_open


LAYER_PATTERN = re.compile(r"(^|\.)layers\.(\d+)(\.|$)")


@dataclass(frozen=True)
class PrunedModelValidation:
    model_dir: str
    model_type: str | None
    architectures: list[str]
    num_hidden_layers: int
    layer_ids_in_weights: list[int]
    safetensor_files: list[str]
    status: str


def validate_pruned_model_dir(model_dir: str | Path) -> PrunedModelValidation:
    path = Path(model_dir)
    config_path = path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json under {path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "num_hidden_layers" not in config:
        raise ValueError("config.json does not contain num_hidden_layers.")
    num_hidden_layers = int(config["num_hidden_layers"])
    if num_hidden_layers <= 0:
        raise ValueError(f"config.num_hidden_layers must be positive, got {num_hidden_layers}.")

    layer_types = config.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) != num_hidden_layers:
        raise ValueError(
            f"config.layer_types length {len(layer_types)} does not match num_hidden_layers={num_hidden_layers}."
        )

    mlp_only_layers = config.get("mlp_only_layers")
    if isinstance(mlp_only_layers, list):
        invalid = [idx for idx in mlp_only_layers if not isinstance(idx, int) or idx < 0 or idx >= num_hidden_layers]
        if invalid:
            raise ValueError(f"config.mlp_only_layers contains invalid layer ids: {invalid}")

    layer_ids, safetensor_files = collect_layer_ids_from_safetensors(path)
    if not layer_ids:
        raise ValueError(f"No model.layers.N.* tensors found in safetensors under {path}")

    expected = set(range(num_hidden_layers))
    actual = set(layer_ids)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(
            "Layer ids in weights do not match config.num_hidden_layers: "
            f"missing={missing}, unexpected={unexpected}, num_hidden_layers={num_hidden_layers}."
        )

    architectures = config.get("architectures") or []
    if isinstance(architectures, str):
        architectures = [architectures]

    return PrunedModelValidation(
        model_dir=str(path),
        model_type=config.get("model_type"),
        architectures=architectures,
        num_hidden_layers=num_hidden_layers,
        layer_ids_in_weights=sorted(actual),
        safetensor_files=safetensor_files,
        status="ok",
    )


def collect_layer_ids_from_safetensors(model_dir: Path) -> tuple[list[int], list[str]]:
    files = safetensor_weight_files(model_dir)
    layer_ids: set[int] = set()
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                match = LAYER_PATTERN.search(key)
                if match:
                    layer_ids.add(int(match.group(2)))
    return sorted(layer_ids), [str(file) for file in files]


def safetensor_weight_files(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"{index_path} does not contain a valid weight_map.")
        names = sorted(set(weight_map.values()))
        files = [model_dir / name for name in names]
    else:
        files = sorted(model_dir.glob("*.safetensors"))

    missing = [str(file) for file in files if not file.exists()]
    if missing:
        raise FileNotFoundError(f"Safetensor files referenced by index are missing: {missing}")
    if not files:
        raise FileNotFoundError(f"No safetensors files found under {model_dir}")
    return files


def main() -> None:
    args = parse_args()
    result = validate_pruned_model_dir(args.model_dir)
    payload = asdict(result)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate pruned Qwen model config/weight layer consistency.")
    parser.add_argument("--model-dir", required=True, help="Pruned Hugging Face model directory.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
