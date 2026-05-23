from qwen_pruner.modeling import _remap_layer_path
from qwen_pruner.selection import choose_block_influence_layers, choose_contiguous_span


def test_choose_contiguous_span_respects_protection():
    distances = [99.0, 0.7, 0.2, 0.6, 0.5, 99.0]
    span = choose_contiguous_span(distances, prune_count=2, protect_first=1, protect_last=1)
    assert span.layers == [2, 3]


def test_choose_block_influence_layers_uses_smallest_distance():
    distances = [99.0, 0.4, 0.1, 0.3, 0.2, 99.0]
    assert choose_block_influence_layers(distances, 2, protect_first=1, protect_last=1) == [2, 4]


def test_remap_layer_path_drops_removed_layer():
    old_to_new = {0: 0, 2: 1, 3: 2}
    assert _remap_layer_path("model.layers.2.self_attn.q_proj", old_to_new) == "model.layers.1.self_attn.q_proj"
    assert _remap_layer_path("model.layers.1.self_attn.q_proj", old_to_new) is None
