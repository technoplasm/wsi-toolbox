"""Slide-level aggregation presets (TITAN, PRISM, FEATHER).

These take per-tile features (+ coordinates for TITAN) and produce a single slide-level vector:
``model = create_slide_preset_model(name)`` then ``aggregate_slide(name, model, features, coords, patch_size_lv0)``
(``aggregate_slide_with_attention`` also returns the attention over the patches, for TITAN and FEATHER).
Each preset's module is imported on first use (TITAN and FEATHER pull in transformers).
"""

import logging
from dataclasses import dataclass

import h5py
import numpy as np
import torch

from ..tile import canonical_tile_source

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SlidePreset:
    """What callers need to know about a slide preset without importing its module.

    Attributes:
        module: The module of this package that builds and runs the model (``"titan"``, ``"prism"``, ``"feather"``).
        tile_sources: Tile feature spaces it accepts, as (tile preset, output) pairs. A group written before the
            ``output`` attr existed is mapped with ``canonical_tile_source`` first, so the old
            ``preset="conch15_768"`` groups count as ("conch15", "proj").
        strict_sources: Refuse features of any other source (``check_tile_source``). The other presets only warn.
        attention: ``aggregate_slide_with_attention`` gives the attention over the patches.
        attention_layers: That attention is per layer (``layer`` selects one).
    """

    module: str
    tile_sources: tuple[tuple[str, str], ...]
    strict_sources: bool = False
    attention: bool = False
    attention_layers: bool = False


SLIDE_PRESETS: dict[str, SlidePreset] = {
    "titan": SlidePreset("titan", (("conch15", "proj"),), attention=True, attention_layers=True),
    "prism": SlidePreset("prism", (("virchow", "concat"),)),
    "feather-conch15": SlidePreset("feather", (("conch15", "proj"),), strict_sources=True, attention=True),
    "feather-uni": SlidePreset("feather", (("uni", "cls"),), strict_sources=True, attention=True),
    "feather-uni2": SlidePreset("feather", (("uni2", "cls"),), strict_sources=True, attention=True),
}

SLIDE_PRESET_NAMES = list(SLIDE_PRESETS)
SLIDE_PRESET_TILE_SOURCES: dict[str, tuple[tuple[str, str], ...]] = {
    name: spec.tile_sources for name, spec in SLIDE_PRESETS.items()
}


def _get_preset(name: str) -> SlidePreset:
    spec = SLIDE_PRESETS.get(name)
    if spec is None:
        raise ValueError(f"Invalid slide preset: {name}. Must be one of {SLIDE_PRESET_NAMES}")
    return spec


def _group_source(grp: h5py.Group) -> tuple[str, str]:
    """``(preset, output)`` of a tile feature group from its attrs (old groups have no ``output``)."""
    preset = grp.attrs.get("preset", "")
    output = grp.attrs.get("output", "")
    return canonical_tile_source(str(preset), str(output) if output else None)


def check_tile_source(grp: h5py.Group, slide_preset: str) -> None:
    """Refuse tile features of another encoder for the presets with ``strict_sources`` (FEATHER).

    The feature dim does not tell the encoders apart (``uni`` and ``conch15`` cls are both 1024), and FEATHER would
    return a plausible-looking vector for the wrong one.

    Raises:
        ValueError: the group's (preset, output) is not a source of such a ``slide_preset``.
    """
    spec = SLIDE_PRESETS.get(slide_preset)
    source = _group_source(grp)
    if spec is not None and spec.strict_sources and source not in spec.tile_sources:
        raise ValueError(
            f"Slide preset '{slide_preset}' requires tile features with (preset, output) in {spec.tile_sources}, "
            f"but '{grp.name.strip('/')}' has {source}"
        )


def create_slide_preset_model(preset: str):
    """Instantiate a slide-level aggregator by preset name.

    Returns the bare model (caller is responsible for .to(device).eval()).
    """
    module = _get_preset(preset).module
    if module == "titan":
        from .titan import create_titan_model  # noqa: PLC0415

        return create_titan_model()
    if module == "prism":
        from .prism import create_prism_model  # noqa: PLC0415

        return create_prism_model()
    from .feather import create_feather_model  # noqa: PLC0415

    return create_feather_model(preset)


def aggregate_slide(preset: str, model, features: torch.Tensor, coords: torch.Tensor, patch_size_lv0: int):
    """Slide embedding ``(B, D)`` from tile features, with ``model`` from ``create_slide_preset_model(preset)``.

    Args:
        preset: Slide preset name.
        model: The preset's model, already on the device of ``features``, in eval mode.
        features: (B, N, D) tile features.
        coords: (B, N, 2) tile (x, y) pixel coordinates, ``{tile_model}/coordinates`` (used by TITAN, ignored by
            PRISM and FEATHER).
        patch_size_lv0: Patch side length in the pixels of ``coords``, the group's ``patch_size`` attr (used by
            TITAN, ignored by PRISM and FEATHER).
    """
    module = _get_preset(preset).module
    if module == "titan":
        from .titan import aggregate  # noqa: PLC0415
    elif module == "prism":
        from .prism import aggregate  # noqa: PLC0415
    else:
        from .feather import aggregate  # noqa: PLC0415
    return aggregate(model, features, coords, patch_size_lv0)


def resolve_attention_layer(layer: int, num_layers: int) -> int:
    """Zero-based index of ``layer`` (negative counts from the end, -1 is the last).

    Raises:
        ValueError: ``layer`` is outside ``-num_layers .. num_layers - 1``.
    """
    if not -num_layers <= layer < num_layers:
        raise ValueError(f"layer must be between {-num_layers} and {num_layers - 1}")
    return layer % num_layers


def aggregate_slide_with_attention(
    preset: str,
    model,
    features: torch.Tensor,
    coords: torch.Tensor,
    patch_size_lv0: int,
    layer: int = -1,
) -> tuple[torch.Tensor, dict[str, np.ndarray], dict[str, int]]:
    """``aggregate_slide`` for one slide that also returns the attention over the patches, from the same forward pass.

    Args:
        preset: A slide preset with ``attention`` (TITAN, FEATHER).
        model, features, coords, patch_size_lv0: As for ``aggregate_slide``, with B = 1.
        layer: The layer of per-layer attention (TITAN's self-attention; zero-based, -1 is the last). Other presets
            take only -1.

    Returns:
        ``(embedding, arrays, attrs)``: the embedding ``(1, D)`` as from ``aggregate_slide``; float32 arrays in the
        order of ``features``, ``pool_attention`` ``(heads, N)`` for every preset (FEATHER: its ABMIL head, which sums
        to 1) and for TITAN also ``self_attention`` ``(heads, N)`` (CLS token to the patches, in ``layer``) and the
        CLS token's own weights ``self_cls_attention`` / ``pool_cls_attention`` ``(heads,)``; and ``attrs``, TITAN's
        resolved ``layer`` and its ``num_layers`` (none for FEATHER).

    Raises:
        ValueError: The preset has no attention, ``layer`` does not apply to it, or B != 1.
    """
    spec = _get_preset(preset)
    if not spec.attention:
        raise ValueError(f"Slide preset '{preset}' has no attention over the patches")
    if layer != -1 and not spec.attention_layers:
        raise ValueError(f"Slide preset '{preset}' has no per-layer attention; layer must be -1")
    if features.shape[0] != 1:
        raise ValueError(f"Attention is computed for one slide at a time, got a batch of {features.shape[0]}")
    if spec.module == "titan":
        from .titan_attention import aggregate_with_attention  # noqa: PLC0415
    else:
        from .feather import aggregate_with_attention  # noqa: PLC0415
    return aggregate_with_attention(model, features, coords, patch_size_lv0, layer)


def resolve_tile_model(
    hdf5_path: str,
    slide_preset: str,
    explicit: str | None = None,
) -> str:
    """Pick the tile model to feed into a slide preset.

    Args:
        hdf5_path: Path to the HDF5 file to scan.
        slide_preset: Name of the slide aggregator (e.g., "titan").
        explicit: When set, return as-is (just warn if attrs/preset mismatches; ValueError with ``strict_sources``).
            When None, scan top-level groups in the file for one whose
            (attrs["preset"], attrs["output"]) is in the compatible-source list for slide_preset
            (old groups without ``output``: ``preset="conch15_768"`` counts as ``("conch15", "proj")``).

    Returns:
        Tile model (the h5 top-level storage key).

    Raises:
        RuntimeError: 0 compatible groups (need to extract first), or
            multiple groups (user must specify --model).
        ValueError: ``explicit`` holds features of another encoder than a ``strict_sources`` preset's.
    """
    if slide_preset not in SLIDE_PRESET_NAMES:
        raise ValueError(f"Unknown slide preset: {slide_preset}. Must be one of {SLIDE_PRESET_NAMES}")

    allowed = SLIDE_PRESET_TILE_SOURCES.get(slide_preset, ())
    if not allowed:
        raise RuntimeError(f"Slide preset '{slide_preset}' has no registered tile sources")

    with h5py.File(hdf5_path, "r") as f:
        if explicit is not None:
            grp = f.get(explicit)
            if grp is None or not isinstance(grp, h5py.Group) or "features" not in grp:
                raise RuntimeError(f"Tile model '{explicit}' not found or has no features in {hdf5_path}")
            check_tile_source(grp, slide_preset)
            source = _group_source(grp)
            if source not in allowed:
                logger.warning(
                    f"Tile group '{explicit}' has (preset, output)={source}, "
                    f"but slide preset '{slide_preset}' expects {allowed}. Proceeding anyway."
                )
            return explicit

        # Auto-resolve: scan top-level groups for compatible preset
        candidates = []
        for k in f.keys():
            obj = f[k]
            if not isinstance(obj, h5py.Group):
                continue
            if "features" not in obj:
                continue
            if _group_source(obj) in allowed:
                candidates.append(k)

        if not candidates:
            preset, output = allowed[0]
            raise RuntimeError(
                f"No tile features compatible with slide preset '{slide_preset}' "
                f"(required (preset, output): {allowed}). "
                f"Run 'wsi-toolbox extract --preset {preset} --outputs {output}' first."
            )
        if len(candidates) > 1:
            raise RuntimeError(
                f"Multiple compatible tile features found in {hdf5_path}: {sorted(candidates)}. "
                f"Specify --model explicitly."
            )

        logger.info(f"Auto-selected tile model: '{candidates[0]}' for slide preset '{slide_preset}'")
        return candidates[0]
