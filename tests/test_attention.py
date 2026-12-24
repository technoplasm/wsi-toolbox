"""Verify inference/storage and rendering are independent, without gated downloads."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from matplotlib import pyplot as plt
from PIL import Image

from wsi_toolbox.commands.aggregate import AggregateCommand
from wsi_toolbox.commands.preview_attention import PreviewAttentionCommand, _load_thumbnail
from wsi_toolbox.presets.slide import SLIDE_PRESET_TILE_SOURCES
from wsi_toolbox.presets.slide.feather import FEATHER_PRESETS, FeatherSlideEncoder
from wsi_toolbox.utils.plot import normalize_attention_scores, render_attention_heatmap

from .test_feather import ReferenceMIL
from .test_titan_attention import ReferenceTitan


class AttentionTests(unittest.TestCase):
    def create_slide(self, path, tile_model="conch15_768", dim=24, cache=False):
        coords = np.array([[8, 0], [0, 8], [0, 0], [8, 8]])
        features = np.random.default_rng(31).normal(size=(4, dim)).astype(np.float32)
        with h5py.File(path, "w") as f:
            group = f.create_group(tile_model)
            group.attrs.update({"preset": tile_model, "patch_size": 8, "mpp": 0.5})
            group.create_dataset("features", data=features)
            group.create_dataset("coordinates", data=coords)
            if cache:
                cache_group = f.create_group("cache/8")
                cache_group.attrs.update({"cols": 2, "rows": 2, "mpp": 0.5})
                cache_group.create_dataset("coordinates", data=coords)
                cache_group.create_dataset("patches", data=np.full((4, 8, 8, 3), 210, dtype=np.uint8))
            else:
                thumbnail = group.create_dataset("thumbnail", data=np.full((16, 16, 3), 200, dtype=np.uint8))
                thumbnail.attrs["source_size"] = [16, 16]
        return features, coords

    def test_feather_stores_probabilities_logits_then_previews_without_features_or_model(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, spec in FEATHER_PRESETS.items():
                tile_model = SLIDE_PRESET_TILE_SOURCES[name][0][0]
                if name == "feather-conch15":
                    tile_model = "conch15_768"
                with self.subTest(preset=name):
                    path = Path(directory) / f"{name}.h5"
                    features, coords = self.create_slide(path, tile_model, spec.feature_dim)
                    backbone = ReferenceMIL(spec.feature_dim).eval()
                    expected_embedding, log_dict = backbone.forward_features(
                        torch.from_numpy(features)[None], return_attention=True
                    )
                    model = FeatherSlideEncoder(backbone, spec.feature_dim)
                    with patch("wsi_toolbox.commands.aggregate.create_slide_preset_model", return_value=model):
                        aggregate = AggregateCommand(name, tile_model, device="cpu", with_attention=True)(str(path))
                    # Aggregation saves numerical results only, without creating images.
                    self.assertEqual(list(Path(directory).glob("*.png")), [])
                    with h5py.File(path, "a") as f:
                        data = f[aggregate.attention_path]
                        expected_logits = log_dict["attention"].detach().numpy()[0]
                        np.testing.assert_allclose(data["pool_attention_logits"][:], expected_logits, atol=1e-6)
                        np.testing.assert_allclose(
                            data["pool_attention"][:], log_dict["attention"].softmax(-1).detach().numpy()[0], atol=1e-6
                        )
                        np.testing.assert_array_equal(data["coordinates"][:], coords)
                        np.testing.assert_allclose(
                            f[aggregate.target_path][:], expected_embedding.detach().numpy()[0], atol=1e-6
                        )
                        self.assertNotIn("pool_cls_attention", data)
                        self.assertNotIn("self_attention", data)
                        del f[f"{tile_model}/features"]
                        del f[f"{tile_model}/coordinates"]
                    original = path.read_bytes()
                    with patch("wsi_toolbox.commands.aggregate.create_slide_preset_model") as load:
                        result = PreviewAttentionCommand(slide_preset=name, size=64)(str(path))
                        load.assert_not_called()
                    self.assertEqual(path.read_bytes(), original)
                    self.assertEqual((result.self_heads, result.pool_heads, result.layer), (0, 1, None))
                    self.assertIsNone(result.self_overview_path)
                    self.assertEqual(result.pool_overview_path, result.overview_path)
                    self.assertEqual(result.attention_path, aggregate.attention_path)
                    self.assertEqual(result.hdf5_path, str(path))
                    output = Path(result.output_dir)
                    self.assertEqual(len(list(output.glob("pool_head_*.png"))), 1)
                    self.assertTrue(Path(result.overview_path).is_file())
                    metadata = json.loads((output / "metadata.json").read_text())
                    self.assertEqual(metadata["slide_preset"], name)
                    self.assertEqual(metadata["thumbnail_source"], "embedded")

    def test_missing_attention_never_triggers_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slide.h5"
            self.create_slide(path)
            original = path.read_bytes()
            with patch("wsi_toolbox.commands.aggregate.create_slide_preset_model") as load:
                with self.assertRaisesRegex(ValueError, "aggregate --with-attention"):
                    PreviewAttentionCommand()(str(path))
                load.assert_not_called()
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(path.with_name("slide_titan_attention").exists())

    def test_overlay_uses_coordinates_and_preserves_background(self):
        thumbnail = Image.new("RGB", (100, 50), "white")
        image = render_attention_heatmap(
            thumbnail,
            np.array([[100, 100], [300, 100]]),
            np.array([0.1, 0.9]),
            patch_size=100,
            source_size=(1000, 500),
            cmap_name="viridis",
            alpha=1,
        )
        low, high = plt.get_cmap("viridis")([0.0, 1.0], bytes=True)[:, :3]
        np.testing.assert_array_equal(image.getpixel((11, 11)), low)
        np.testing.assert_array_equal(image.getpixel((31, 11)), high)
        self.assertEqual(image.getpixel((50, 40)), (255, 255, 255))
        np.testing.assert_array_equal(normalize_attention_scores(np.array([2.0, 2.0])), [0.5, 0.5])

    def test_wsi_extent_matches_extraction_level(self):
        with patch("wsi_toolbox.commands.preview_attention.create_wsi_file") as create:
            wsi = create.return_value
            wsi.get_mpp.return_value = 0.25
            wsi.get_original_size.return_value = (400, 200)
            wsi.generate_thumbnail.return_value = np.zeros((50, 100, 3), dtype=np.uint8)
            thumbnail, extent, source = _load_thumbnail(
                "unused.h5", "conch15_768", {"mpp": 0.5, "level_used": 1}, 8, 100, "slide.svs"
            )
            self.assertEqual(extent, (200, 100))
            self.assertEqual(thumbnail.size, (100, 50))
            self.assertEqual(source, "wsi")

    def test_titan_single_forward_saves_all_heads_then_renders_two_sheets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slide.h5"
            _, coords = self.create_slide(path, cache=True)
            model = ReferenceTitan()
            with (
                patch("wsi_toolbox.commands.aggregate.create_slide_preset_model", return_value=model),
                patch.object(
                    model, "encode_slide_from_patch_features", wraps=model.encode_slide_from_patch_features
                ) as run,
            ):
                aggregate = AggregateCommand("titan", "conch15_768", device="cpu", with_attention=True)(str(path))
                self.assertEqual(run.call_count, 1)
            with h5py.File(path) as f:
                data = f[aggregate.attention_path]
                np.testing.assert_array_equal(data["coordinates"][:], coords)
                self.assertEqual(data["self_attention"].shape, (12, 4))
                self.assertEqual(data["pool_attention"].shape, (8, 4))
                np.testing.assert_allclose(
                    data["self_attention"][:].sum(1) + data["self_cls_attention"][:], 1, atol=1e-6
                )
            original = path.read_bytes()
            with patch("wsi_toolbox.commands.aggregate.create_slide_preset_model") as load:
                result = PreviewAttentionCommand(size=64)(str(path))
                load.assert_not_called()
            output = Path(result.output_dir)
            self.assertEqual(len(list(output.glob("self_head_*.png"))), 12)
            self.assertEqual(len(list(output.glob("pool_head_*.png"))), 8)
            self.assertEqual(result.overview_path, result.self_overview_path)
            self.assertTrue(Path(result.self_overview_path).is_file())
            self.assertTrue(Path(result.pool_overview_path).is_file())
            with Image.open(result.thumbnail_path) as image:
                self.assertEqual(image.size, (64, 64))
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["thumbnail_source"], "cache")
            self.assertEqual(metadata["layer"], 1)
            with self.assertRaisesRegex(FileExistsError, "not empty"):
                PreviewAttentionCommand()(str(path))
            self.assertEqual(path.read_bytes(), original)

    def test_attention_cache_missing_layer_changes_and_overwrite_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slide.h5"
            self.create_slide(path)
            with (
                patch(
                    "wsi_toolbox.commands.aggregate.create_slide_preset_model",
                    side_effect=lambda *a, **k: ReferenceTitan(),
                ) as load,
            ):
                normal = AggregateCommand("titan", "conch15_768", device="cpu")
                normal(str(path))
                attention = AggregateCommand("titan", "conch15_768", device="cpu", with_attention=True)
                result = attention(str(path))
                self.assertFalse(result.skipped)  # Existing feature alone cannot satisfy --with-attention.
                self.assertEqual(load.call_count, 2)
                self.assertTrue(attention(str(path)).skipped)
                self.assertEqual(load.call_count, 2)
                with self.assertRaisesRegex(ValueError, "another layer"):
                    AggregateCommand("titan", "conch15_768", with_attention=True, attention_layer=0)(str(path))
                normal.overwrite = True
                normal(str(path))
                with h5py.File(path) as f:
                    self.assertNotIn(result.attention_path, f)
                self.assertEqual(load.call_count, 3)
        with self.assertRaisesRegex(ValueError, "only applicable to TITAN"):
            AggregateCommand("feather-conch15", "conch15_768", with_attention=True, attention_layer=0)
        with self.assertRaisesRegex(ValueError, "not supported"):
            AggregateCommand("prism", "virchow_2560", with_attention=True)


if __name__ == "__main__":
    unittest.main()
