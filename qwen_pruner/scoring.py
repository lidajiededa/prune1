from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F


def cosine_distance(a: torch.Tensor, b: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean token-wise cosine distance between two hidden-state tensors."""

    cosine = F.cosine_similarity(a.float(), b.float(), dim=-1)
    distance = 1.0 - cosine
    if attention_mask is None:
        return distance.mean()

    mask = attention_mask.to(device=distance.device, dtype=distance.dtype)
    return (distance * mask).sum() / mask.sum().clamp_min(1.0)


def accumulate_layer_distances(
    hidden_states: Iterable[torch.Tensor],
    attention_mask: torch.Tensor | None,
    sums: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    states = list(hidden_states)
    for layer in range(len(states) - 1):
        sums[layer] += cosine_distance(states[layer], states[layer + 1], attention_mask).detach().cpu()
        counts[layer] += 1


def accumulate_span_distances(
    hidden_states: Iterable[torch.Tensor],
    attention_mask: torch.Tensor | None,
    prune_count: int,
    protect_first: int,
    protect_last: int,
    sums: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    states = list(hidden_states)
    num_layers = len(states) - 1
    last_start = num_layers - protect_last - prune_count
    for start in range(protect_first, last_start + 1):
        end_state = start + prune_count
        sums[start] += cosine_distance(states[start], states[end_state], attention_mask).detach().cpu()
        counts[start] += 1


def average_scores(sums: torch.Tensor, counts: torch.Tensor) -> list[float]:
    values: list[float] = []
    for total, count in zip(sums.tolist(), counts.tolist()):
        values.append(float("inf") if count == 0 else float(total / count))
    return values
