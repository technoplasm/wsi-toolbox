"""Saving the attention (aggregate --with-attention) and drawing it (preview-attention), without gated downloads."""

import h5py
import numpy as np
import pytest
import torch
from matplotlib import pyplot as plt
from PIL import Image

from wsi_toolbox.commands import aggregate as aggregate_module
from wsi_toolbox.commands import preview_attention as preview_module
from wsi_toolbox.commands.aggregate import AggregateCommand
from wsi_toolbox.commands.preview_attention import PreviewAttentionCommand
from wsi_toolbox.presets.slide import SLIDE_PRESET_TILE_SOURCES, aggregate_slide_with_attention
from wsi_toolbox.presets.slide.feather import FEATHER_PRESETS, FeatherSlideEncoder
from wsi_toolbox.utils.plot import normalize_attention_scores, render_attention_heatmap

from .conftest import IMAGE_SIZE, PATCH_SIZE, ReferenceMIL, ReferenceTitan

# Unsorted patches of the 128 px PNG slide (png_path) on its 32 px grid
COORDS = np.array([[64, 0], [0, 32], [0, 0], [96, 96]])


def _write_tiles(path, tile_model="conch15_768", dim=24, preset="conch15", output="proj"):
    features = np.random.default_rng(31).normal(size=(len(COORDS), dim)).astype(np.float32)
    with h5py.File(path, "w") as f:
        group = f.create_group(tile_model)
        group.attrs.update(preset=preset, output=output, patch_size=PATCH_SIZE, mpp=0.5)
        group.create_dataset("features", data=features)
        group.create_dataset("coordinates", data=COORDS)
    return features


def _use_model(monkeypatch, make_model):
    """Make AggregateCommand load ``make_model()``; returns the list of loaded preset names."""
    loads = []
    monkeypatch.setattr(aggregate_module, "create_slide_preset_model", lambda name: loads.append(name) or make_model())
    return loads


@pytest.mark.parametrize("name", list(FEATHER_PRESETS))
def test_feather_saves_pool_weights_then_previews_without_the_model(tmp_path, png_path, monkeypatch, name):
    spec = FEATHER_PRESETS[name]
    preset, output = SLIDE_PRESET_TILE_SOURCES[name][0]
    path = tmp_path / "slide.h5"
    features = _write_tiles(path, preset, spec.feature_dim, preset, output)
    backbone = ReferenceMIL(spec.feature_dim).eval()
    expected_embedding, log_dict = backbone.forward_features(torch.from_numpy(features)[None], return_attention=True)
    _use_model(monkeypatch, lambda: FeatherSlideEncoder(backbone, spec.feature_dim))

    aggregate = AggregateCommand(name, preset, device="cpu", with_attention=True)(str(path), on_progress=None)
    assert aggregate.attention_layer is None
    assert list(tmp_path.glob("*.png")) == [tmp_path / "slide.png"]  # aggregation draws nothing
    with h5py.File(path, "a") as f:
        saved = f[aggregate.attention_path]
        assert set(saved) == {"coordinates", "pool_attention"}
        assert dict(saved.attrs) == {"patch_size": PATCH_SIZE, "mpp": 0.5}
        expected = log_dict["attention"].softmax(-1).detach().numpy()[0]
        np.testing.assert_allclose(saved["pool_attention"][:], expected, atol=1e-6)
        np.testing.assert_array_equal(saved["coordinates"][:], COORDS)
        np.testing.assert_allclose(f[aggregate.target_path][:], expected_embedding.detach().numpy()[0], atol=1e-6)
        # The preview needs neither the features nor the coordinates of the tile group
        del f[f"{preset}/features"]
        del f[f"{preset}/coordinates"]

    original = path.read_bytes()
    loads = _use_model(monkeypatch, lambda: None)
    result = PreviewAttentionCommand(name, thumbnail_size=64)(str(path), wsi_path=png_path, on_progress=None)
    assert loads == []
    assert path.read_bytes() == original
    assert (result.self_heads, result.pool_heads, result.layer, result.n_patches) == (0, 1, None, len(COORDS))
    assert (result.slide_preset, result.tile_model, result.attention_path) == (name, preset, aggregate.attention_path)
    assert result.self_overview_path is None
    out = tmp_path / f"slide_{name}_attention"
    assert result.output_dir == str(out) and result.hdf5_path == str(path)
    assert sorted(p.name for p in out.iterdir()) == ["pool_head_01.png", "pool_overview.png", "thumbnail.png"]


def test_titan_single_forward_saves_all_heads_then_renders_two_sheets(tmp_path, png_path, monkeypatch, collect):
    path = tmp_path / "slide.h5"
    _write_tiles(path)
    model = ReferenceTitan().eval()
    calls = []
    forward = model.encode_slide_from_patch_features
    monkeypatch.setattr(model, "encode_slide_from_patch_features", lambda *a: calls.append(1) or forward(*a))
    _use_model(monkeypatch, lambda: model)

    aggregate = AggregateCommand("titan", "conch15_768", device="cpu", with_attention=True)(str(path), on_progress=None)
    assert len(calls) == 1 and aggregate.attention_layer == 1
    with h5py.File(path) as f:
        saved = f[aggregate.attention_path]
        np.testing.assert_array_equal(saved["coordinates"][:], COORDS)
        assert saved["self_attention"].shape == (12, len(COORDS))
        assert saved["pool_attention"].shape == (8, len(COORDS))
        np.testing.assert_allclose(saved["self_attention"][:].sum(1) + saved["self_cls_attention"][:], 1, atol=1e-6)
        assert (saved.attrs["layer"], saved.attrs["num_layers"]) == (1, 2)

    original = path.read_bytes()
    result = PreviewAttentionCommand(thumbnail_size=64)(str(path), wsi_path=png_path, on_progress=collect)
    assert collect.phases == ["Loading attention", "Rendering heads", "Writing overview"]
    assert [e.total for e in collect.events if e.phase == "Rendering heads"][-1] == 20
    out = tmp_path / "slide_titan_attention"
    assert len(list(out.glob("self_head_*.png"))) == 12
    assert len(list(out.glob("pool_head_*.png"))) == 8
    assert result.self_overview_path == str(out / "self_overview.png")
    assert result.pool_overview_path == str(out / "pool_overview.png")
    assert (out / "self_overview.png").is_file() and (out / "pool_overview.png").is_file()
    assert result.layer == 1
    with Image.open(result.thumbnail_path) as image:
        assert image.size == (64, 64)
    with pytest.raises(FileExistsError, match="not empty"):
        PreviewAttentionCommand()(str(path), wsi_path=png_path, on_progress=None)
    assert path.read_bytes() == original


def test_saved_attention_is_reused_only_for_its_layer(tmp_path, monkeypatch):
    path = str(tmp_path / "slide.h5")
    _write_tiles(path)
    loads = _use_model(monkeypatch, lambda: ReferenceTitan().eval())

    def aggregate(**kwargs):
        return AggregateCommand("titan", "conch15_768", device="cpu", **kwargs)(path, on_progress=None)

    aggregate()
    # An embedding alone does not do for --with-attention
    assert not aggregate(with_attention=True, attention_layer=1).skipped
    assert len(loads) == 2
    # The saved last layer, asked for by -1 or by its index
    assert aggregate(with_attention=True).skipped
    assert aggregate(with_attention=True, attention_layer=1).skipped
    assert len(loads) == 2
    with pytest.raises(ValueError, match="layer 1"):
        aggregate(with_attention=True, attention_layer=0)
    assert aggregate(with_attention=True, attention_layer=0, overwrite=True).attention_layer == 0
    assert aggregate(with_attention=True, attention_layer=-2).skipped
    with pytest.raises(ValueError, match="between -2 and 1"):
        aggregate(with_attention=True, attention_layer=2)
    # -O without --with-attention: the embedding is written again and the attention removed
    result = aggregate(overwrite=True)
    with h5py.File(path) as f:
        assert result.target_path in f and "conch15_768/aggregates/titan/attention" not in f
    assert len(loads) == 4


def test_missing_attention_or_wsi_never_triggers_inference(tmp_path, png_path, monkeypatch):
    path = tmp_path / "slide.h5"
    _write_tiles(path)
    original = path.read_bytes()
    loads = _use_model(monkeypatch, lambda: None)
    with pytest.raises(ValueError, match="aggregate --with-attention"):
        PreviewAttentionCommand()(str(path), wsi_path=png_path, on_progress=None)
    assert path.read_bytes() == original
    with h5py.File(path, "a") as f:
        saved = f.create_group("conch15_768/aggregates/titan/attention")
        saved.create_dataset("coordinates", data=COORDS)
        saved.create_dataset("pool_attention", data=np.ones((1, len(COORDS))))
        saved.attrs["patch_size"] = PATCH_SIZE
    with pytest.raises(FileNotFoundError, match="--wsi"):
        PreviewAttentionCommand()(str(path), on_progress=None)
    assert loads == []
    assert not (tmp_path / "slide_titan_attention").exists()


def test_arguments_are_checked():
    with pytest.raises(ValueError, match="per-layer"):
        AggregateCommand("feather-conch15", "conch15_768", with_attention=True, attention_layer=0)
    with pytest.raises(ValueError, match="per-layer"):
        AggregateCommand("titan", "conch15_768", attention_layer=0)
    with pytest.raises(ValueError, match="not supported"):
        AggregateCommand("prism", "virchow_2560", with_attention=True)
    with pytest.raises(ValueError, match="saves no attention"):
        PreviewAttentionCommand("prism")
    with pytest.raises(ValueError, match="no attention"):
        aggregate_slide_with_attention("prism", None, torch.zeros(1, 1, 1), torch.zeros(1, 1, 2), 1)
    with pytest.raises(ValueError, match="layer must be -1"):
        aggregate_slide_with_attention("feather-uni", None, torch.zeros(1, 1, 1), torch.zeros(1, 1, 2), 1, layer=0)


def test_overlay_uses_coordinates_and_preserves_background():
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
    assert image.getpixel((50, 40)) == (255, 255, 255)
    np.testing.assert_array_equal(normalize_attention_scores(np.array([2.0, 2.0])), [0.5, 0.5])


def test_heatmap_lands_on_its_patch(tmp_path, png_path):
    """One hot patch at (64, 32) of the 128 px slide: on the 64 px thumbnail it covers x 32-47, y 16-31."""
    path = tmp_path / "slide.h5"
    coords = np.array([[x, y] for y in range(0, IMAGE_SIZE, PATCH_SIZE) for x in range(0, IMAGE_SIZE, PATCH_SIZE)])
    weights = (coords == [64, 32]).all(axis=1).astype(np.float32)
    with h5py.File(path, "w") as f:
        saved = f.create_group("uni2/aggregates/feather-uni2/attention")
        saved.create_dataset("coordinates", data=coords)
        saved.create_dataset("pool_attention", data=weights[None])
        saved.attrs.update(patch_size=PATCH_SIZE, mpp=0.5, level_used=0)
    command = PreviewAttentionCommand("feather-uni2", cmap="gray", alpha=1.0, normalization="minmax", thumbnail_size=64)
    result = command(str(path), wsi_path=png_path, on_progress=None)
    with Image.open(f"{result.output_dir}/pool_head_01.png") as image:
        bright = np.asarray(image)[..., 0] > 128
    ys, xs = np.where(bright)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (32, 47, 16, 31)


def test_wsi_extent_matches_extraction_level(monkeypatch):
    class FakeWSI:
        def get_mpp(self):
            return 0.25

        def get_original_size(self):
            return (400, 200)

        def generate_thumbnail(self, width=-1, height=-1):
            assert (width, height) == (100, -1)
            return np.zeros((50, 100, 3), dtype=np.uint8)

    monkeypatch.setattr(preview_module, "create_wsi_file", lambda path: FakeWSI())
    thumbnail, extent = preview_module._wsi_thumbnail("slide.svs", {"mpp": 0.5, "level_used": 1}, 100)
    assert extent == (200, 100)
    assert thumbnail.size == (100, 50)
