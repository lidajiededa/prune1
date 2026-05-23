from __future__ import annotations

import gc
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class PruneResult:
    kept_layers: list[int]
    removed_layers: list[int]
    num_layers_before: int
    num_layers_after: int
    params_before: int
    params_after: int


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def prune_decoder_layers(model: torch.nn.Module, layers_to_remove: list[int]) -> PruneResult:
    """Remove decoder blocks from a Hugging Face Qwen/Qwen-MoE model in-place."""

    parent, attr_name, layers = find_decoder_layers(model)
    num_layers_before = len(layers)
    removed = sorted(set(layers_to_remove))
    _validate_layer_ids(removed, num_layers_before)

    params_before = count_parameters(model)
    kept = [old_idx for old_idx in range(num_layers_before) if old_idx not in set(removed)]
    new_layers = torch.nn.ModuleList([layers[old_idx] for old_idx in kept])
    setattr(parent, attr_name, new_layers)
    _update_layer_indices(new_layers)
    _update_config_after_prune(model.config, kept)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch, "npu") and hasattr(torch.npu, "empty_cache"):
        torch.npu.empty_cache()

    return PruneResult(
        kept_layers=kept,
        removed_layers=removed,
        num_layers_before=num_layers_before,
        num_layers_after=len(new_layers),
        params_before=params_before,
        params_after=count_parameters(model),
    )


@contextmanager
def temporary_pruned_decoder_layers(model: torch.nn.Module, layers_to_remove: list[int]):
    """Temporarily remove decoder layers for calibration scoring, then restore the model."""

    parent, attr_name, layers = find_decoder_layers(model)
    original_layers = layers
    num_layers_before = len(original_layers)
    removed = sorted(set(layers_to_remove))
    _validate_layer_ids(removed, num_layers_before)
    kept = [old_idx for old_idx in range(num_layers_before) if old_idx not in set(removed)]
    original_config_values = _snapshot_config(model.config)

    try:
        new_layers = torch.nn.ModuleList([original_layers[old_idx] for old_idx in kept])
        setattr(parent, attr_name, new_layers)
        _update_layer_indices(new_layers)
        _update_config_after_prune(model.config, kept)
        yield
    finally:
        setattr(parent, attr_name, original_layers)
        _update_layer_indices(original_layers)
        _restore_config(model.config, original_config_values)


def find_decoder_layers(model: torch.nn.Module) -> tuple[Any, str, torch.nn.ModuleList]:
    candidate_paths = (
        "model.layers",
        "language_model.model.layers",
        "base_model.model.model.layers",
    )
    for path in candidate_paths:
        resolved = _resolve_parent(model, path)
        if resolved is None:
            continue
        parent, attr_name = resolved
        layers = getattr(parent, attr_name)
        if isinstance(layers, torch.nn.ModuleList):
            return parent, attr_name, layers
    raise AttributeError("Could not find a decoder ModuleList at a known Qwen layer path.")


def _resolve_parent(obj: Any, dotted_path: str) -> tuple[Any, str] | None:
    parts = dotted_path.split(".")
    current = obj
    for part in parts[:-1]:
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    if not hasattr(current, parts[-1]):
        return None
    return current, parts[-1]


def _validate_layer_ids(layer_ids: list[int], num_layers: int) -> None:
    for layer_id in layer_ids:
        if layer_id < 0 or layer_id >= num_layers:
            raise ValueError(f"Layer id {layer_id} is outside [0, {num_layers - 1}].")
    if len(layer_ids) >= num_layers:
        raise ValueError("Cannot remove all decoder layers.")


def _update_layer_indices(layers: torch.nn.ModuleList) -> None:
    for new_idx, layer in enumerate(layers):
        for module in layer.modules():
            if hasattr(module, "layer_idx"):
                setattr(module, "layer_idx", new_idx)


def _update_config_after_prune(config: Any, kept_layers: list[int]) -> None:
    old_to_new = {old: new for new, old in enumerate(kept_layers)}
    if hasattr(config, "num_hidden_layers"):
        config.num_hidden_layers = len(kept_layers)
    if hasattr(config, "max_window_layers") and isinstance(config.max_window_layers, int):
        config.max_window_layers = min(config.max_window_layers, len(kept_layers))
    if hasattr(config, "num_layers"):
        config.num_layers = len(kept_layers)
    if hasattr(config, "layer_types") and isinstance(config.layer_types, list):
        config.layer_types = [config.layer_types[old] for old in kept_layers if old < len(config.layer_types)]
    if hasattr(config, "mlp_only_layers") and isinstance(config.mlp_only_layers, list):
        config.mlp_only_layers = [
            old_to_new[old] for old in config.mlp_only_layers if old in old_to_new
        ]
    if hasattr(config, "quantization_config") and isinstance(config.quantization_config, dict):
        _remap_quantization_config(config.quantization_config, old_to_new)


def _snapshot_config(config: Any) -> dict[str, Any]:
    keys = (
        "num_hidden_layers",
        "max_window_layers",
        "num_layers",
        "layer_types",
        "mlp_only_layers",
        "quantization_config",
    )
    snapshot: dict[str, Any] = {}
    for key in keys:
        if hasattr(config, key):
            value = getattr(config, key)
            if isinstance(value, (dict, list)):
                import copy

                value = copy.deepcopy(value)
            snapshot[key] = value
    return snapshot


def _restore_config(config: Any, snapshot: dict[str, Any]) -> None:
    for key, value in snapshot.items():
        setattr(config, key, value)


def _remap_quantization_config(quantization_config: dict[str, Any], old_to_new: dict[int, int]) -> None:
    for key, value in list(quantization_config.items()):
        quantization_config[key] = _remap_quantization_value(value, old_to_new)


def _remap_quantization_value(value: Any, old_to_new: dict[int, int]) -> Any:
    if isinstance(value, str):
        return _remap_layer_path(value, old_to_new)
    if isinstance(value, list):
        remapped = [_remap_quantization_value(item, old_to_new) for item in value]
        return [item for item in remapped if item is not None]
    if isinstance(value, tuple):
        remapped = [_remap_quantization_value(item, old_to_new) for item in value]
        return tuple(item for item in remapped if item is not None)
    if isinstance(value, dict):
        return {
            key: remapped
            for key, item in value.items()
            if (remapped := _remap_quantization_value(item, old_to_new)) is not None
        }
    return value


def _remap_layer_path(path: str, old_to_new: dict[int, int]) -> str | None:
    pattern = re.compile(r"(^|\.)layers\.(\d+)(\.|$)")
    match = pattern.search(path)
    if not match:
        return path
    old_idx = int(match.group(2))
    if old_idx not in old_to_new:
        return None
    start, end = match.span(2)
    return f"{path[:start]}{old_to_new[old_idx]}{path[end:]}"
