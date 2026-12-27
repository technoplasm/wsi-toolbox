"""FEATHER's feature contract, without downloading gated weights."""

import h5py
import numpy as np
import pytest
import torch

from wsi_toolbox.commands import aggregate as aggregate_module
from wsi_toolbox.commands.aggregate import AggregateCommand
from wsi_toolbox.presets.slide import (
    SLIDE_PRESET_TILE_SOURCES,
    SLIDE_PRESETS,
    aggregate_slide,
    create_slide_preset_model,
    feather,
    resolve_tile_model,
)
from wsi_toolbox.presets.slide.feather import FEATHER_PRESETS, FeatherSlideEncoder

from .conftest import ReferenceMIL

ALLOW_PATTERNS = ["*.json", "*.py", "*.safetensors", "*.bin"]


@pytest.fixture(autouse=True)
def _no_global_patches(monkeypatch):
    """The stand-in models need no transformers shims; keep them out of this test process."""
    monkeypatch.setattr(feather, "apply_remote_code_compat_patches", lambda: None)
    torch.manual_seed(23)


def _fake_loading(monkeypatch, backbone, loading_info=None):
    """Make ``create_feather_model`` load ``backbone``; returns the recorded (download, load) calls."""
    calls = {}

    def download(*args, **kwargs):
        calls["download"] = (args, kwargs)
        return "/cache/snapshots/revision"

    def load(*args, **kwargs):
        calls["load"] = (args, kwargs)
        return backbone, loading_info or {}

    monkeypatch.setattr(feather, "snapshot_download", download)
    monkeypatch.setattr(feather.AutoModel, "from_pretrained", load)
    return calls


def test_registry_matches_the_feather_module():
    assert {name for name, spec in SLIDE_PRESETS.items() if spec.module == "feather"} == set(FEATHER_PRESETS)
    assert all(SLIDE_PRESETS[name].strict_sources for name in FEATHER_PRESETS)
    assert not SLIDE_PRESETS["titan"].strict_sources and not SLIDE_PRESETS["prism"].strict_sources


@pytest.mark.parametrize("name", list(FEATHER_PRESETS))
def test_pretrained_presets_return_preclassifier_features(monkeypatch, name):
    spec = FEATHER_PRESETS[name]
    backbone = ReferenceMIL(spec.feature_dim).eval()
    calls = _fake_loading(monkeypatch, backbone)
    model = create_slide_preset_model(name).eval()
    assert calls["download"] == ((spec.hub_id,), {"allow_patterns": ALLOW_PATTERNS})
    assert calls["load"] == (
        ("/cache/snapshots/revision",),
        {"trust_remote_code": True, "num_classes": 0, "local_files_only": True, "output_loading_info": True},
    )

    features = torch.randn(1, 7, spec.feature_dim)
    expected, _ = backbone.forward_features(features)
    result = model.encode_slide_from_patch_features(features)
    torch.testing.assert_close(aggregate_slide(name, model, features, None, 512), result)
    assert result.shape == (1, 512)
    assert not result.requires_grad
    torch.testing.assert_close(result, expected)
    # ABMIL is permutation invariant
    torch.testing.assert_close(model.encode_slide_from_patch_features(features[:, [4, 1, 6, 2, 0, 5, 3]]), result)


def test_half_precision_checkpoint_runs_on_float32_features(monkeypatch):
    _fake_loading(monkeypatch, ReferenceMIL(1024).to(torch.bfloat16))
    model = create_slide_preset_model("feather-uni").eval()
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert model.encode_slide_from_patch_features(torch.randn(1, 4, 1024)).dtype == torch.float32


def test_incomplete_checkpoint_never_returns_a_randomly_initialized_encoder(monkeypatch):
    _fake_loading(monkeypatch, ReferenceMIL(768), {"missing_keys": ["model.patch_embed.0.weight"]})
    with pytest.raises(RuntimeError, match="Incomplete FEATHER checkpoint"):
        create_slide_preset_model("feather-conch15")


@pytest.mark.parametrize("extra_keys", [[], ["model.patch_embed.extra"], ["model.classifier.extra"]])
def test_only_unused_classifier_keys_are_allowed(monkeypatch, extra_keys):
    classifier_keys = ["model.classifier.weight", "model.classifier.bias"]
    _fake_loading(monkeypatch, ReferenceMIL(768), {"unexpected_keys": classifier_keys + extra_keys})
    if extra_keys:
        with pytest.raises(RuntimeError, match="Incomplete FEATHER checkpoint"):
            create_slide_preset_model("feather-conch15")
    else:
        assert isinstance(create_slide_preset_model("feather-conch15"), FeatherSlideEncoder)


@pytest.mark.parametrize("features", [torch.randn(4, 1024), torch.empty(0, 768), torch.full((3, 768), float("nan"))])
def test_invalid_input_is_refused(features):
    model = FeatherSlideEncoder(ReferenceMIL(768), 768).eval()
    with pytest.raises(ValueError):
        model.encode_slide_from_patch_features(features)


def test_model_dimensions_are_checked(monkeypatch):
    with pytest.raises(ValueError, match="preset expects"):
        FeatherSlideEncoder(ReferenceMIL(1024), 768)
    model = FeatherSlideEncoder(ReferenceMIL(768), 768).eval()
    monkeypatch.setattr(model.model, "forward_features", lambda *a, **k: (torch.zeros(1, 108), {}))
    with pytest.raises(RuntimeError, match="slide features"):
        model.encode_slide_from_patch_features(torch.randn(3, 768))


@pytest.mark.parametrize("name", list(FEATHER_PRESETS))
def test_aggregation_writes_the_embedding(tmp_path, monkeypatch, name):
    spec = FEATHER_PRESETS[name]
    path = str(tmp_path / "slide.h5")
    features = np.random.default_rng(41).normal(size=(9, spec.feature_dim)).astype(np.float32)
    preset, output = SLIDE_PRESET_TILE_SOURCES[name][0]
    with h5py.File(path, "w") as f:
        group = f.create_group(name)
        group.create_dataset("features", data=features)
        group.create_dataset("coordinates", data=np.arange(18).reshape(9, 2) * 512)
        group.attrs.update(preset=preset, output=output, patch_size=512)
    tile_model = resolve_tile_model(path, name)
    backbone = ReferenceMIL(spec.feature_dim).eval()
    expected, _ = backbone.forward_features(torch.from_numpy(features)[None])
    model = FeatherSlideEncoder(backbone, spec.feature_dim)
    loads = []
    monkeypatch.setattr(aggregate_module, "create_slide_preset_model", lambda n: loads.append(n) or model)

    command = AggregateCommand(name, tile_model, device="cpu")
    result = command(path, on_progress=None)
    assert (result.feature_dim, result.n_patches) == (512, 9)
    with h5py.File(path, "r") as f:
        np.testing.assert_allclose(f[result.target_path][:], expected.detach().numpy()[0], atol=1e-6)
    assert command(path, on_progress=None).skipped
    assert loads == [name]


def test_incompatible_encoder_fails_before_model_download(tmp_path, monkeypatch):
    path = str(tmp_path / "slide.h5")
    with h5py.File(path, "w") as f:
        group = f.create_group("custom")
        group.create_dataset("features", data=np.ones((3, 768), dtype=np.float32))
        group.attrs["preset"] = "phikon2"
    with pytest.raises(ValueError, match="requires tile features"):
        resolve_tile_model(path, "feather-conch15", explicit="custom")
    loads = []
    monkeypatch.setattr(aggregate_module, "create_slide_preset_model", lambda n: loads.append(n))
    with pytest.raises(ValueError, match="requires tile features"):
        AggregateCommand("feather-conch15", "custom", device="cpu")(path, on_progress=None)
    assert loads == []
