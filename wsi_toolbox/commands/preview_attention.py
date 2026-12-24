"""Render stored TITAN/FEATHER attention without loading a model or running inference."""

import json
import math
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
from pydantic import BaseModel

from ..progress import UNSET, ProgressSink, Reporter, Unset
from ..utils.plot import plot_attention_overview, render_attention_heatmap
from ..wsi_files import create_wsi_file, find_wsi_for_h5
from ._base import make_reporter


class PreviewAttentionResult(BaseModel):
    output_dir: str
    overview_path: str
    thumbnail_path: str
    hdf5_path: str
    attention_path: str
    n_patches: int
    self_heads: int
    pool_heads: int
    layer: int | None
    slide_preset: str = "titan"
    self_overview_path: str | None = None
    pool_overview_path: str | None = None


def _thumbnail_size(source_size: tuple[float, float], size: int) -> tuple[int, int]:
    scale = size / max(source_size)
    return tuple(max(1, round(side * scale)) for side in source_size)


def _wsi_thumbnail(wsi, attrs, size):
    """Thumbnail of a slide and the slide's extent in the stored patch coordinate system."""
    # WSI-toolbox stores coordinates at the extraction level, not necessarily
    # level 0. Convert the WSI extent into that coordinate system.
    mpp = float(attrs.get("mpp", 0))
    base_mpp = float(wsi.get_mpp())
    if not math.isfinite(base_mpp) or base_mpp <= 0:
        raise ValueError("WSI must have a positive, finite MPP")
    if attrs.get("level_used", 0) != 0 and mpp <= 0:
        raise ValueError("Extraction-level MPP is required for non-level-0 patch coordinates")
    scale = mpp / base_mpp if mpp > 0 else 1.0
    original_size = wsi.get_original_size()
    source_size = tuple(side / scale for side in original_size)
    if original_size[0] >= original_size[1]:
        thumbnail = wsi.generate_thumbnail(width=size)
    else:
        thumbnail = wsi.generate_thumbnail(height=size)
    return Image.fromarray(thumbnail).convert("RGB"), source_size, "wsi"


def _load_thumbnail(hdf5_path, tile_model, attrs, patch_size, size, wsi_path):
    """Return a thumbnail and its extent in the stored patch coordinate system."""
    wsi_path = wsi_path or find_wsi_for_h5(hdf5_path)
    if wsi_path:
        wsi = create_wsi_file(str(wsi_path))
        try:
            return _wsi_thumbnail(wsi, attrs, size)
        finally:
            if hasattr(wsi, "close"):
                wsi.close()

    with h5py.File(hdf5_path, "r") as f:
        group = f[tile_model]
        if "thumbnail" in group:
            dataset = group["thumbnail"]
            source_size = tuple(float(side) for side in dataset.attrs["source_size"])
            if len(source_size) != 2 or not all(math.isfinite(side) and side > 0 for side in source_size):
                raise ValueError("Embedded thumbnail source_size must contain a positive finite width and height")
            thumbnail = Image.fromarray(dataset[:]).convert("RGB")
            thumbnail.thumbnail((size, size), Image.Resampling.LANCZOS)
            return thumbnail, source_size, "embedded"
        cache = f.get(f"cache/{patch_size}")
        if cache is None or "patches" not in cache or "coordinates" not in cache:
            raise FileNotFoundError("No WSI or matching patch cache found; supply wsi_path (CLI: --wsi)")
        mpp = float(attrs.get("mpp", 0))
        cache_mpp = float(cache.attrs.get("mpp", 0))
        if mpp > 0 and cache_mpp > 0 and not np.isclose(mpp, cache_mpp):
            raise ValueError("Patch cache and tile features use different coordinate resolutions")
        coords = cache["coordinates"][:]
        if not len(coords):
            raise ValueError("Patch cache is empty")
        cols, rows = int(cache.attrs.get("cols", 0)), int(cache.attrs.get("rows", 0))
        source_size = (
            max(cols * patch_size, int(coords[:, 0].max()) + patch_size),
            max(rows * patch_size, int(coords[:, 1].max()) + patch_size),
        )
        thumbnail = Image.new("RGB", _thumbnail_size(source_size, size), "white")
        scale = np.asarray(thumbnail.size) / np.asarray(source_size)
        for coord, patch in zip(coords, cache["patches"]):
            left, top = np.floor(coord * scale).astype(int)
            right, bottom = np.ceil((coord + patch_size) * scale).astype(int)
            image = Image.fromarray(patch).convert("RGB")
            thumbnail.paste(image.resize((right - left, bottom - top), Image.Resampling.LANCZOS), (left, top))
    return thumbnail, source_size, "cache"


class PreviewAttentionCommand:
    """Heatmaps of the attention over the patches, one image per head plus overview sheets.

    Reads raw attention saved by AggregateCommand in HDF5.
    Only display normalization and rendering happen here; inference belongs to AggregateCommand.
    """

    def __init__(
        self,
        tile_model: str | None = None,
        cmap: str = "jet",
        alpha: float = 0.5,
        normalization: str = "percentile",
        size: int = 1024,
        overwrite: bool = False,
        slide_preset: str = "titan",
    ):
        plt.get_cmap(cmap)
        if not 0 <= alpha <= 1 or size <= 0:
            raise ValueError("alpha must be between 0 and 1, and size must be positive")
        if normalization not in ("percentile", "minmax"):
            raise ValueError("normalization must be 'percentile' or 'minmax'")
        self.tile_model = tile_model
        self.cmap = cmap
        self.alpha = alpha
        self.normalization = normalization
        self.size = size
        self.overwrite = overwrite
        self.slide_preset = slide_preset

    def _read_hdf5(self, source: Path, wsi_path):
        with h5py.File(source, "r") as f:
            tile_model = self.tile_model
            if not tile_model:
                candidates = [key for key in f if f"{key}/aggregates/{self.slide_preset}/attention" in f]
                if len(candidates) > 1:
                    raise ValueError(
                        f"Multiple saved attention groups: {candidates}; specify tile_model (CLI: --model)"
                    )
                tile_model = candidates[0] if candidates else None
            attention_path = f"{tile_model}/aggregates/{self.slide_preset}/attention"
            if attention_path not in f:
                raise ValueError(
                    "No saved attention; run aggregate --with-attention "
                    f"--slide-preset {self.slide_preset} first. Preview does not run inference."
                )
            saved = f[attention_path]
            scores = {key: saved[key][:] for key in saved}
            attrs = dict(saved.attrs)
            metadata = {
                "slide_preset": self.slide_preset,
                "tile_model": tile_model,
                "layer": int(attrs["layer"]) if "layer" in attrs else None,
            }
        patch_size = int(attrs["patch_size"])
        thumbnail, source_size, thumbnail_source = _load_thumbnail(
            str(source), tile_model, attrs, patch_size, self.size, wsi_path
        )
        metadata["thumbnail_source"] = thumbnail_source
        return scores, patch_size, thumbnail, source_size, metadata, attention_path

    def __call__(
        self,
        hdf5_path: str,
        output_dir: str | None = None,
        wsi_path: str | None = None,
        *,
        on_progress: ProgressSink | None | Unset = UNSET,
        should_cancel: Callable[[], bool] | None = None,
    ) -> PreviewAttentionResult:
        """
        Progress phases: "Loading attention" -> "Rendering heads" (one step per head) -> "Writing overview".

        Args:
            hdf5_path: HDF5 file with attention saved by ``AggregateCommand(with_attention=True)`` (read only)
            output_dir: None -> ``{stem}_{slide_preset}_attention`` next to the file
            wsi_path: Slide for the thumbnail. None -> the WSI next to the file, then ``{tile_model}/thumbnail``,
                then ``cache/{patch_size}``.
            on_progress: Progress sink. Not given -> ``defaults.progress``; None -> silent.
            should_cancel: Polled after every head; True raises ``Cancelled``.
        """
        reporter = make_reporter(on_progress, should_cancel)
        with reporter:
            return self._run(hdf5_path, output_dir, wsi_path, reporter)

    def _run(
        self, hdf5_path: str, output_dir: str | None, wsi_path: str | None, reporter: Reporter
    ) -> PreviewAttentionResult:
        reporter.phase("Loading attention")
        source = Path(hdf5_path)
        output = Path(output_dir) if output_dir else source.with_name(source.stem + f"_{self.slide_preset}_attention")
        if output.exists() and any(output.iterdir()) and not self.overwrite:
            raise FileExistsError(f"Output directory is not empty: {output}; use overwrite=True (CLI: --overwrite)")
        scores, patch_size, thumbnail, source_size, metadata, attention_path = self._read_hdf5(source, wsi_path)
        coords = scores["coordinates"]
        pool_scores = scores["pool_attention"]
        self_scores = scores.get("self_attention", np.empty((0, len(coords)), dtype=np.float32))
        if coords.ndim != 2 or coords.shape[1] != 2 or not len(coords) or not np.isfinite(coords).all():
            raise ValueError("Saved coordinates must be finite nonempty (N, 2)")
        for values in (self_scores, pool_scores):
            if values.ndim != 2 or values.shape[1] != len(coords) or not np.isfinite(values).all():
                raise ValueError("Saved attention must be finite (heads, N) in coordinate order")
        if not len(pool_scores) or patch_size <= 0:
            raise ValueError("Saved attention needs at least one pooling head and a positive patch_size")
        layer = metadata.get("layer")
        slide_preset = metadata.get("slide_preset", self.slide_preset)
        output.mkdir(parents=True, exist_ok=True)
        reporter.phase("Rendering heads", total=len(self_scores) + len(pool_scores))
        maps = []
        for prefix, head_scores in (("self", self_scores), ("pool", pool_scores)):
            head_maps = []
            for head, values in enumerate(head_scores, start=1):
                image = render_attention_heatmap(
                    thumbnail,
                    coords,
                    values,
                    patch_size,
                    source_size,
                    cmap_name=self.cmap,
                    alpha=self.alpha,
                    normalization=self.normalization,
                )
                image.save(output / f"{prefix}_head_{head:02d}.png")
                head_maps.append(image)
                reporter.advance()
            maps.append(head_maps)
        reporter.phase("Writing overview")
        self_overview = output / "self_overview.png" if maps[0] else None
        pool_overview = output / ("pool_overview.png" if maps[0] else "overview.png")
        overview_groups = [(pool_overview, [], maps[1])]
        if self_overview is not None:
            overview_groups.insert(0, (self_overview, maps[0], []))
        for path, self_maps, pool_maps in overview_groups:
            figure = plot_attention_overview(
                thumbnail,
                self_maps,
                pool_maps,
                layer,
                self.cmap,
                self.normalization,
                pool_label="Pool" if slide_preset == "titan" else "FEATHER",
            )
            try:
                figure.savefig(path, dpi=150, bbox_inches="tight")
            finally:
                plt.close(figure)
        thumbnail.save(output / "thumbnail.png")
        metadata.update(
            normalization=self.normalization,
            cmap=self.cmap,
            alpha=self.alpha,
            hdf5_path=str(source.resolve()),
            attention_path=attention_path,
        )
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return PreviewAttentionResult(
            output_dir=str(output),
            overview_path=str(self_overview or pool_overview),
            thumbnail_path=str(output / "thumbnail.png"),
            hdf5_path=str(source),
            attention_path=attention_path,
            n_patches=len(coords),
            self_heads=len(self_scores),
            pool_heads=len(pool_scores),
            layer=layer,
            slide_preset=slide_preset,
            self_overview_path=str(self_overview) if self_overview is not None else None,
            pool_overview_path=str(pool_overview),
        )
