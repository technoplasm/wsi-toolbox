"""Shared fixtures: a tiny CPU model preset, a small PNG "slide", and an event-collecting sink.

No GPU, no model downloads.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
import torch
from PIL import Image
from torch import nn

import wsi_toolbox as wt
from wsi_toolbox.presets.tile import TilePreset
from wsi_toolbox.progress import ProgressEvent

IMAGE_SIZE = 128
PATCH_SIZE = 32
GRID = IMAGE_SIZE // PATCH_SIZE  # 4x4 = 16 patches
FEATURE_DIM = 8


def _make_tiny_model():
    import torch  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    class TinyViT(nn.Module):
        """ViT-shaped stub: forward_features returns (B, 1 + tokens, dim) with a CLS token first."""

        def __init__(self, dim: int = FEATURE_DIM, kernel: int = 16):
            super().__init__()
            self.patch_embed = nn.Module()
            self.patch_embed.proj = nn.Conv2d(3, dim, kernel_size=kernel, stride=kernel)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))

        def forward_features(self, x):
            tokens = self.patch_embed.proj(x).flatten(2).transpose(1, 2)  # (B, N, dim)
            cls = self.cls_token.expand(tokens.shape[0], -1, -1) + tokens.mean(dim=1, keepdim=True)
            return torch.cat([cls, tokens], dim=1)

    return TinyViT()


class CollectSink:
    """Sink that records every ProgressEvent."""

    def __init__(self):
        self.events: list[ProgressEvent] = []

    def __call__(self, event: ProgressEvent) -> None:
        self.events.append(event)

    @property
    def phases(self) -> list[str]:
        """Distinct phase names in order of first appearance (excluding the done event)."""
        seen: list[str] = []
        for e in self.events:
            if e.done:
                continue
            if not seen or seen[-1] != e.phase:
                seen.append(e.phase)
        return seen


@pytest.fixture(autouse=True)
def quiet_defaults():
    """Keep tests silent and independent of process defaults."""
    saved = wt.defaults.model_copy()
    wt.set_default_progress(None)
    wt.defaults.preset = None
    wt.set_default_device("cpu")
    yield
    wt.defaults.preset = saved.preset
    wt.defaults.device = saved.device
    wt.defaults.progress = saved.progress


@pytest.fixture
def tiny_preset() -> TilePreset:
    return TilePreset(name="tiny", create_model=_make_tiny_model, norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5))


@pytest.fixture
def png_path(tmp_path) -> str:
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 200, size=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    path = tmp_path / "slide.png"
    Image.fromarray(arr).save(path)
    return str(path)


@pytest.fixture
def collect() -> CollectSink:
    return CollectSink()


PYRAMID_SIZE = (1000, 700)  # (width, height): not a multiple of the tile size on purpose
PYRAMID_TILE = 128


def _smooth_rgb(width: int, height: int) -> np.ndarray:
    """Deterministic smooth RGB image (JPEG-friendly, so lossy comparisons stay tight)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    r = 128 + 100 * np.sin(xx / 37.0)
    g = 128 + 100 * np.cos(yy / 23.0)
    b = 128 + 60 * np.sin((xx + yy) / 51.0)
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


def write_pyramid_tiff(path, width: int, height: int, levels: int = 3, tile: int = PYRAMID_TILE) -> str:
    """Tiled JPEG pyramidal TIFF, one page per 2x level. Level sizes use floor (like PyramidCommand)."""
    base = _smooth_rgb(width, height)
    with tifffile.TiffWriter(path) as tw:
        for i in range(levels):
            size = (max(1, width >> i), max(1, height >> i))
            level = base if i == 0 else np.asarray(Image.fromarray(base).resize(size, Image.Resampling.BOX))
            tw.write(
                level,
                tile=(tile, tile),
                compression="jpeg",
                photometric="rgb",
                resolution=(1e4 / 0.5, 1e4 / 0.5),
                resolutionunit="CENTIMETER",
            )
    return str(path)


@pytest.fixture
def pyramid_tiff(tmp_path) -> str:
    """A small tiled, JPEG-compressed, 3-level pyramidal TIFF (1000 x 700, 2x steps)."""
    return write_pyramid_tiff(tmp_path / "pyramid.tif", *PYRAMID_SIZE)


@pytest.fixture
def odd_pyramid_tiff(tmp_path) -> str:
    """Odd-sized pyramid: native levels are a pixel short of the DZI levels (floor vs ceil)."""
    return write_pyramid_tiff(tmp_path / "odd.tif", 1001, 699, levels=4)


class ReferenceMIL(nn.Module):
    """FEATHER-shaped ABMIL stand-in: ``forward_features`` as in MIL-Lab (``log_dict['attention']`` before the
    softmax), and a classification forward that must not be used."""

    def __init__(self, in_dim: int):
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


class ReferenceAttention(nn.Module):
    """TITAN-shaped self-attention (fused qkv, 12 heads of 2 dims) that keeps its full weights for comparison."""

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
    """TITAN-shaped single-query contrastive pooler (8 heads) that keeps its full weights for comparison."""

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
    """TITAN stand-in with the module layout ``extract_titan_attention`` hooks (2 layers, 24 dims)."""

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
        # Token order as in TITAN's preprocess_features (vision_transformer.py of MahmoodLab/TITAN): the (x, y) grid
        # flattened x-major after shifting to the smallest coordinate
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
