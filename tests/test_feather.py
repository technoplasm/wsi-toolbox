"""Verify FEATHER's feature contract without downloading gated weights."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch import nn

from wsi_toolbox.commands.aggregate import AggregateCommand
from wsi_toolbox.presets.slide import (
    SLIDE_PRESET_TILE_SOURCES,
    aggregate_slide,
    create_slide_preset_model,
    resolve_tile_model,
)
from wsi_toolbox.presets.slide.feather import FEATHER_PRESETS, FeatherSlideEncoder


class ReferenceMIL(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.config = SimpleNamespace(in_dim=in_dim, embed_dim=512)
        self.patch_embed = nn.Sequential(nn.Linear(in_dim, 512), nn.ReLU())
        self.attention = nn.Sequential(nn.Linear(512, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward_features(self, features, return_attention=False):
        patches = self.patch_embed(features)
        logits = self.attention(patches).transpose(1, 2)
        pooled = torch.bmm(logits.softmax(-1), patches).squeeze(1)
        return pooled, {"attention": logits if return_attention else None}

    def forward(self, *args, **kwargs):
        raise AssertionError("Classification forward must not be used for slide aggregation")


class FeatherTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)

    def test_all_three_pretrained_presets_return_preclassifier_features(self):
        self.assertEqual(len(FEATHER_PRESETS), 3)
        for name, spec in FEATHER_PRESETS.items():
            with self.subTest(preset=name):
                backbone = ReferenceMIL(spec.feature_dim).eval()
                with (
                    patch(
                        "wsi_toolbox.presets.slide.feather.AutoModel.from_pretrained", return_value=(backbone, {})
                    ) as load,
                    patch(
                        "wsi_toolbox.presets.slide.feather.snapshot_download",
                        return_value="/cache/snapshots/fixed_revision",
                    ) as download,
                ):
                    model = create_slide_preset_model(name).eval()
                download.assert_called_once_with(
                    spec.hub_id,
                    allow_patterns=["*.json", "*.py", "*.safetensors", "*.bin"],
                )
                load.assert_called_once_with(
                    "/cache/snapshots/fixed_revision",
                    trust_remote_code=True,
                    num_classes=0,
                    local_files_only=True,
                    output_loading_info=True,
                )
                features = torch.randn(1, 7, spec.feature_dim)
                expected, _ = backbone.forward_features(features)
                result = model.encode_slide_from_patch_features(features)
                torch.testing.assert_close(aggregate_slide(name, model, features, None, 512), result)
                self.assertEqual(result.shape, (1, 512))
                self.assertFalse(result.requires_grad)
                torch.testing.assert_close(result, expected)
                torch.testing.assert_close(
                    model.encode_slide_from_patch_features(features[:, [4, 1, 6, 2, 0, 5, 3]]), result
                )

    def test_incomplete_checkpoint_never_returns_a_randomly_initialized_encoder(self):
        backbone = ReferenceMIL(768)
        with (
            patch(
                "wsi_toolbox.presets.slide.feather.AutoModel.from_pretrained",
                return_value=(backbone, {"missing_keys": ["model.patch_embed.0.weight"]}),
            ),
            patch("wsi_toolbox.presets.slide.feather.snapshot_download", return_value="/cache/snapshots/revision"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Incomplete FEATHER checkpoint"):
                create_slide_preset_model("feather-conch15")

    def test_only_unused_classifier_keys_are_allowed(self):
        classifier_keys = ["model.classifier.weight", "model.classifier.bias"]
        for extra_keys in ([], ["model.patch_embed.extra"], ["model.classifier.extra"]):
            with (
                self.subTest(extra_keys=extra_keys),
                patch(
                    "wsi_toolbox.presets.slide.feather.AutoModel.from_pretrained",
                    return_value=(ReferenceMIL(768), {"unexpected_keys": classifier_keys + extra_keys}),
                ),
                patch("wsi_toolbox.presets.slide.feather.snapshot_download", return_value="/cache/snapshots/revision"),
            ):
                if extra_keys:
                    with self.assertRaisesRegex(RuntimeError, "Incomplete FEATHER checkpoint"):
                        create_slide_preset_model("feather-conch15")
                else:
                    self.assertIsInstance(create_slide_preset_model("feather-conch15"), FeatherSlideEncoder)

    def test_input_and_output_dimensions_are_checked(self):
        model = FeatherSlideEncoder(ReferenceMIL(768), 768).eval()
        for features in (torch.randn(4, 1024), torch.empty(0, 768), torch.full((3, 768), float("nan"))):
            with self.subTest(shape=features.shape), self.assertRaises(ValueError):
                model.encode_slide_from_patch_features(features)
        with self.assertRaisesRegex(ValueError, "preset expects"):
            FeatherSlideEncoder(ReferenceMIL(1024), 768)
        with patch.object(model.model, "forward_features", return_value=(torch.zeros(1, 108), {})):
            with self.assertRaisesRegex(RuntimeError, "slide features"):
                model.encode_slide_from_patch_features(torch.randn(3, 768))

    def test_aggregation_writes_the_embedding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slide.h5"
            for name, spec in FEATHER_PRESETS.items():
                with self.subTest(preset=name):
                    features = np.random.default_rng(41).normal(size=(9, spec.feature_dim)).astype(np.float32)
                    with h5py.File(path, "a") as f:
                        preset, output = SLIDE_PRESET_TILE_SOURCES[name][0]
                        group = f.create_group(name)
                        group.create_dataset("features", data=features)
                        group.create_dataset("coordinates", data=np.arange(18).reshape(9, 2) * 512)
                        group.attrs.update(preset=preset, output=output, patch_size=512)
                    tile_model = resolve_tile_model(str(path), name)
                    backbone = ReferenceMIL(spec.feature_dim).eval()
                    expected, _ = backbone.forward_features(torch.from_numpy(features)[None])
                    model = FeatherSlideEncoder(backbone, spec.feature_dim)
                    command = AggregateCommand(name, tile_model, device="cpu")
                    with patch("wsi_toolbox.commands.aggregate.create_slide_preset_model", return_value=model) as load:
                        result = command(str(path))
                    self.assertEqual(result.feature_dim, 512)
                    self.assertEqual(result.n_patches, 9)
                    with h5py.File(path, "r") as f:
                        np.testing.assert_allclose(f[result.target_path][:], expected.detach().numpy()[0], atol=1e-6)
                    with patch("wsi_toolbox.commands.aggregate.create_slide_preset_model") as load:
                        self.assertTrue(command(str(path)).skipped)
                        load.assert_not_called()

    def test_incompatible_encoder_fails_before_model_download(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slide.h5"
            with h5py.File(path, "w") as f:
                group = f.create_group("custom")
                group.create_dataset("features", data=np.ones((3, 768), dtype=np.float32))
                group.attrs["preset"] = "phikon2"
            with self.assertRaisesRegex(ValueError, "requires tile features"):
                resolve_tile_model(str(path), "feather-conch15", explicit="custom")
            with patch("wsi_toolbox.commands.aggregate.create_slide_preset_model") as load:
                with self.assertRaisesRegex(ValueError, "requires tile features"):
                    AggregateCommand("feather-conch15", "custom", device="cpu")(str(path))
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
