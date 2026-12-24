"""Attention extraction against independently computed full attention matrices."""

import unittest

import torch
from torch import nn

from wsi_toolbox.presets.slide.titan_attention import extract_titan_attention


class ReferenceAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads = 12
        self.qkv = nn.Linear(24, 72)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.proj = nn.Linear(24, 24)

    def forward(self, x, attn_bias):
        q, k, v = self.qkv(x).reshape(1, x.shape[1], 3, 12, 2).permute(2, 0, 3, 1, 4).unbind(0)
        self.reference_weights = ((q @ k.transpose(-2, -1)) / (2**0.5) + attn_bias).softmax(-1)
        return self.proj((self.reference_weights @ v).transpose(1, 2).reshape_as(x))


class ReferencePool(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 24))
        self.attn = nn.MultiheadAttention(24, 8)
        self.norm = nn.LayerNorm(24)

    def forward(self, x):
        keys = self.norm(x).transpose(0, 1)
        result, self.reference_weights = self.attn(
            self.query.unsqueeze(1), keys, keys, need_weights=True, average_attn_weights=False
        )
        return result.transpose(0, 1).squeeze(1)


class ReferenceTitan(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = nn.Module()
        self.vision_encoder.blocks = nn.Module()
        self.vision_encoder.blocks.modules_list = nn.ModuleList(
            [nn.ModuleDict({"attn": ReferenceAttention()}), nn.ModuleDict({"attn": ReferenceAttention()})]
        )
        self.vision_encoder.attn_pool_type = "parallel"
        self.vision_encoder.attn_pool_contrastive = ReferencePool()
        self.fail_after_self = False

    def encode_slide_from_patch_features(self, features, coords, patch_size):
        grid = (coords[0] - coords[0].amin(0)) // patch_size
        order = torch.argsort(grid[:, 0] * (grid[:, 1].amax() + 1) + grid[:, 1])
        x = torch.cat([torch.ones(1, 1, 24), features[:, order]], dim=1)
        # Include a nonzero CLS bias so tests catch omission of the supplied bias.
        bias = torch.arange(12 * x.shape[1] ** 2).reshape(1, 12, x.shape[1], x.shape[1]) * 0.001
        for block in self.vision_encoder.blocks.modules_list:
            x = x + block["attn"](x, attn_bias=bias)
        if self.fail_after_self:
            raise RuntimeError("inference failed")
        return self.vision_encoder.attn_pool_contrastive(x)


class TitanAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = ReferenceTitan().eval()
        self.features = torch.randn(4, 24)
        # Intentionally unsorted, offset and sparse in the feature grid.
        self.coords = torch.tensor([[120, 80], [100, 100], [100, 80], [140, 100]])

    def test_weights_match_full_matrices_and_embedding_is_unchanged(self):
        for layer in (0, -1):
            with self.subTest(layer=layer), torch.inference_mode():
                before = self.model.encode_slide_from_patch_features(self.features[None], self.coords[None], 20).clone()
                result = extract_titan_attention(self.model, self.features, self.coords, 20, layer)
                inverse = torch.tensor([2, 1, 0, 3])
                block = self.model.vision_encoder.blocks.modules_list[layer]
                expected_self = block["attn"].reference_weights[0, :, 0]
                expected_pool = self.model.vision_encoder.attn_pool_contrastive.reference_weights[0, :, 0]
                torch.testing.assert_close(result.slide_embedding, before, rtol=0, atol=0)
                torch.testing.assert_close(result.self_attention, expected_self[:, 1:][:, inverse])
                torch.testing.assert_close(result.pool_attention, expected_pool[:, 1:][:, inverse])
                torch.testing.assert_close(result.self_attention.sum(1) + result.self_cls_attention, torch.ones(12))
                torch.testing.assert_close(result.pool_attention.sum(1) + result.pool_cls_attention, torch.ones(8))
                self.assertEqual(result.layer, layer % 2)
        self.assert_no_hooks()

    def assert_no_hooks(self):
        for module in self.model.modules():
            self.assertFalse(module._forward_pre_hooks)

    def test_hooks_removed_after_failure(self):
        self.model.fail_after_self = True
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            extract_titan_attention(self.model, self.features, self.coords, 20)
        self.assert_no_hooks()

    def test_invalid_inputs_fail_before_inference(self):
        with self.assertRaisesRegex(ValueError, "layer"):
            extract_titan_attention(self.model, self.features, self.coords, 20, layer=2)
        with self.assertRaisesRegex(ValueError, "same TITAN grid cell"):
            extract_titan_attention(self.model, self.features, torch.zeros_like(self.coords), 20)
        zero_features = self.features.clone()
        zero_features[0] = 0
        with self.assertRaisesRegex(ValueError, "All-zero"):
            extract_titan_attention(self.model, zero_features, self.coords, 20)
        self.assert_no_hooks()


if __name__ == "__main__":
    unittest.main()
