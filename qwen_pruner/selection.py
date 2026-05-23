from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LayerScore:
    layer: int
    distance: float


@dataclass(frozen=True)
class SpanScore:
    start: int
    end: int
    distance: float

    @property
    def layers(self) -> list[int]:
        return list(range(self.start, self.end + 1))


def eligible_layers(num_layers: int, protect_first: int, protect_last: int) -> list[int]:
    if protect_first < 0 or protect_last < 0:
        raise ValueError("Protection counts must be non-negative.")
    start = protect_first
    stop = num_layers - protect_last
    if stop <= start:
        raise ValueError("No layers are eligible after applying protection bounds.")
    return list(range(start, stop))


def choose_block_influence_layers(
    layer_distances: list[float],
    prune_count: int,
    protect_first: int = 1,
    protect_last: int = 1,
) -> list[int]:
    """Choose individual layers with the smallest input-output distance."""

    _validate_prune_count(prune_count, len(layer_distances), protect_first, protect_last)
    candidates = [
        LayerScore(layer=layer, distance=layer_distances[layer])
        for layer in eligible_layers(len(layer_distances), protect_first, protect_last)
    ]
    candidates.sort(key=lambda item: (item.distance, item.layer))
    return sorted(item.layer for item in candidates[:prune_count])


def choose_contiguous_span(
    span_distances: list[float],
    prune_count: int,
    protect_first: int = 1,
    protect_last: int = 1,
) -> SpanScore:
    """Choose a contiguous layer span whose endpoints have the smallest distance."""

    num_layers = len(span_distances)
    _validate_prune_count(prune_count, num_layers, protect_first, protect_last)
    last_start = num_layers - protect_last - prune_count
    candidates = [
        SpanScore(start=start, end=start + prune_count - 1, distance=span_distances[start])
        for start in range(protect_first, last_start + 1)
    ]
    if not candidates:
        raise ValueError("No contiguous span is eligible for the requested prune_count.")
    return min(candidates, key=lambda item: (item.distance, item.start))


def _validate_prune_count(num_to_prune: int, num_layers: int, protect_first: int, protect_last: int) -> None:
    eligible = num_layers - protect_first - protect_last
    if num_to_prune <= 0:
        raise ValueError("prune_count must be positive.")
    if num_to_prune >= num_layers:
        raise ValueError("prune_count must be smaller than the number of model layers.")
    if num_to_prune > eligible:
        raise ValueError(
            f"prune_count={num_to_prune} exceeds eligible layers ({eligible}) "
            f"after protect_first={protect_first}, protect_last={protect_last}."
        )
