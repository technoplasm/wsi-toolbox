"""TITAN attention extraction against independently computed full attention matrices."""

import pytest
import torch

from wsi_toolbox.presets.slide import resolve_attention_layer
from wsi_toolbox.presets.slide.titan_attention import extract_titan_attention

from .conftest import ReferenceTitan

# Intentionally unsorted, offset and sparse in the feature grid; TITAN's token t + 1 is the patch INVERSE[t]
COORDS = torch.tensor([[120, 80], [100, 100], [100, 80], [140, 100]])
INVERSE = torch.tensor([2, 1, 0, 3])


@pytest.fixture
def model():
    torch.manual_seed(17)
    return ReferenceTitan().eval()


@pytest.fixture
def features():
    return torch.randn(4, 24)


def _assert_no_hooks(model):
    assert not any(module._forward_pre_hooks for module in model.modules())


@pytest.mark.parametrize("layer", [0, -1])
def test_weights_match_full_matrices_and_embedding_is_unchanged(model, features, layer):
    with torch.inference_mode():
        before = model.encode_slide_from_patch_features(features[None], COORDS[None], 20).clone()
        result = extract_titan_attention(model, features, COORDS, 20, layer)
    block = model.vision_encoder.blocks.modules_list[layer]
    expected_self = block["attn"].reference_weights[0, :, 0]
    expected_pool = model.vision_encoder.attn_pool_contrastive.reference_weights[0, :, 0]
    torch.testing.assert_close(result.slide_embedding, before, rtol=0, atol=0)
    torch.testing.assert_close(result.self_attention, expected_self[:, 1:][:, INVERSE])
    torch.testing.assert_close(result.pool_attention, expected_pool[:, 1:][:, INVERSE])
    torch.testing.assert_close(result.self_attention.sum(1) + result.self_cls_attention, torch.ones(12))
    torch.testing.assert_close(result.pool_attention.sum(1) + result.pool_cls_attention, torch.ones(8))
    assert (result.layer, result.num_layers) == (layer % 2, 2)
    _assert_no_hooks(model)


def test_hooks_removed_after_failure(model, features):
    model.fail_after_self = True
    with pytest.raises(RuntimeError, match="inference failed"):
        extract_titan_attention(model, features, COORDS, 20)
    _assert_no_hooks(model)


def test_invalid_inputs_fail_before_inference(model, features):
    with pytest.raises(ValueError, match="layer"):
        extract_titan_attention(model, features, COORDS, 20, layer=2)
    with pytest.raises(ValueError, match="same TITAN grid cell"):
        extract_titan_attention(model, features, torch.zeros_like(COORDS), 20)
    zero_features = features.clone()
    zero_features[0] = 0
    with pytest.raises(ValueError, match="All-zero"):
        extract_titan_attention(model, zero_features, COORDS, 20)
    _assert_no_hooks(model)


def test_resolve_attention_layer():
    assert [resolve_attention_layer(layer, 3) for layer in (0, 2, -1, -3)] == [0, 2, 2, 0]
    for layer in (3, -4):
        with pytest.raises(ValueError, match="between -3 and 2"):
            resolve_attention_layer(layer, 3)
