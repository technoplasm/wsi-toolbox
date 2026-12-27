"""Render the attention saved by ``AggregateCommand(with_attention=True)``; loads no model and runs no inference."""

import math
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
from pydantic import BaseModel

from ..presets.slide import SLIDE_PRESETS
from ..progress import UNSET, ProgressSink, Reporter, Unset
from ..utils.plot import plot_attention_overview, render_attention_heatmap
from ..wsi_files import create_wsi_file, find_wsi_for_h5
from ._base import make_reporter

_ATTENTION_PRESETS = [name for name, spec in SLIDE_PRESETS.items() if spec.attention]


class PreviewAttentionResult(BaseModel):
    slide_preset: str
    tile_model: str
    attention_path: str
    hdf5_path: str
    output_dir: str
    self_overview_path: str | None  # None without self-attention (FEATHER)
    pool_overview_path: str
    thumbnail_path: str
    n_patches: int
    self_heads: int
    pool_heads: int
    layer: int | None  # TITAN's self-attention layer (zero-based)


def _wsi_thumbnail(wsi_path: str, attrs, thumbnail_size: int) -> tuple[Image.Image, tuple[float, float]]:
    """Thumbnail of a slide and the slide's extent in the stored patch coordinate system."""
    wsi = create_wsi_file(wsi_path)
    try:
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
            thumbnail = wsi.generate_thumbnail(width=thumbnail_size)
        else:
            thumbnail = wsi.generate_thumbnail(height=thumbnail_size)
    finally:
        if hasattr(wsi, "close"):
            wsi.close()
    return Image.fromarray(thumbnail).convert("RGB"), source_size


class PreviewAttentionCommand:
    """Heatmaps of the attention over the patches on the slide thumbnail, one image per head plus overview sheets.

    Reads the raw attention saved by ``AggregateCommand(with_attention=True)``; only the display normalization and the
    rendering happen here.
    """

    def __init__(
        self,
        slide_preset: str = "titan",
        tile_model: str | None = None,
        cmap: str = "jet",
        alpha: float = 0.5,
        normalization: str = "percentile",
        thumbnail_size: int = 1024,
        overwrite: bool = False,
    ):
        """
        Args:
            slide_preset: Slide preset whose saved attention to draw (one with attention: TITAN, FEATHER).
            tile_model: Tile features group the attention belongs to. None -> the only group with saved attention
                for ``slide_preset``.
            cmap: Matplotlib colormap.
            alpha: Heatmap opacity (0 to 1).
            normalization: ``"percentile"`` (rank within the head) or ``"minmax"``.
            thumbnail_size: Longest side of the thumbnail in pixels.
            overwrite: Write into a non-empty output directory.
        """
        if slide_preset not in _ATTENTION_PRESETS:
            raise ValueError(f"Slide preset '{slide_preset}' saves no attention; use one of {_ATTENTION_PRESETS}")
        plt.get_cmap(cmap)
        if not 0 <= alpha <= 1 or thumbnail_size <= 0:
            raise ValueError("alpha must be between 0 and 1, and thumbnail_size must be positive")
        if normalization not in ("percentile", "minmax"):
            raise ValueError("normalization must be 'percentile' or 'minmax'")
        self.slide_preset = slide_preset
        self.tile_model = tile_model
        self.cmap = cmap
        self.alpha = alpha
        self.normalization = normalization
        self.thumbnail_size = thumbnail_size
        self.overwrite = overwrite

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
            wsi_path: Slide for the thumbnail. None -> the WSI next to the file (``find_wsi_for_h5``).
            on_progress: Progress sink. Not given -> ``defaults.progress``; None -> silent.
            should_cancel: Polled after every head; True raises ``Cancelled``.
        """
        reporter = make_reporter(on_progress, should_cancel)
        with reporter:
            return self._run(hdf5_path, output_dir, wsi_path, reporter)

    def _find_tile_model(self, f: h5py.File) -> str:
        candidates = [key for key in f if f"{key}/aggregates/{self.slide_preset}/attention" in f]
        if len(candidates) > 1:
            raise ValueError(f"Multiple saved attention groups: {candidates}; specify tile_model (CLI: --model)")
        if not candidates:
            raise ValueError(
                f"No saved attention; run aggregate --with-attention --slide-preset {self.slide_preset} first. "
                "Preview does not run inference."
            )
        return candidates[0]

    def _run(
        self, hdf5_path: str, output_dir: str | None, wsi_path: str | None, reporter: Reporter
    ) -> PreviewAttentionResult:
        reporter.phase("Loading attention")
        source = Path(hdf5_path)
        output = Path(output_dir) if output_dir else source.with_name(f"{source.stem}_{self.slide_preset}_attention")
        if output.exists() and any(output.iterdir()) and not self.overwrite:
            raise FileExistsError(f"Output directory is not empty: {output}; use overwrite=True (CLI: --overwrite)")
        with h5py.File(source, "r") as f:
            tile_model = self.tile_model or self._find_tile_model(f)
            attention_path = f"{tile_model}/aggregates/{self.slide_preset}/attention"
            if attention_path not in f:
                raise ValueError(
                    f"No saved attention at {attention_path}; run aggregate --with-attention "
                    f"--slide-preset {self.slide_preset} first. Preview does not run inference."
                )
            saved = f[attention_path]
            coords = saved["coordinates"][:]
            pool_scores = saved["pool_attention"][:]
            self_scores = saved["self_attention"][:] if "self_attention" in saved else np.empty((0, len(coords)))
            attrs = dict(saved.attrs)
        if any(scores.ndim != 2 or scores.shape[1] != len(coords) for scores in (self_scores, pool_scores)):
            raise ValueError(f"Saved attention in {attention_path} does not match its coordinates")
        layer = int(attrs["layer"]) if "layer" in attrs else None
        patch_size = int(attrs["patch_size"])

        wsi_path = wsi_path or find_wsi_for_h5(str(source))
        if wsi_path is None:
            raise FileNotFoundError(f"No WSI next to {source} for the thumbnail; supply wsi_path (CLI: --wsi)")
        thumbnail, source_size = _wsi_thumbnail(str(wsi_path), attrs, self.thumbnail_size)

        output.mkdir(parents=True, exist_ok=True)
        reporter.phase("Rendering heads", total=len(self_scores) + len(pool_scores))
        maps = {}
        for prefix, head_scores in (("self", self_scores), ("pool", pool_scores)):
            maps[prefix] = []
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
                maps[prefix].append(image)
                reporter.advance()

        reporter.phase("Writing overview")
        self_overview = output / "self_overview.png" if maps["self"] else None
        pool_overview = output / "pool_overview.png"
        sheets = [(pool_overview, [], maps["pool"])]
        if self_overview is not None:
            sheets.insert(0, (self_overview, maps["self"], []))
        for path, self_maps, pool_maps in sheets:
            figure = plot_attention_overview(thumbnail, self_maps, pool_maps, layer, self.cmap, self.normalization)
            try:
                figure.savefig(path, dpi=150, bbox_inches="tight")
            finally:
                plt.close(figure)
        thumbnail_path = output / "thumbnail.png"
        thumbnail.save(thumbnail_path)
        return PreviewAttentionResult(
            slide_preset=self.slide_preset,
            tile_model=tile_model,
            attention_path=attention_path,
            hdf5_path=str(source),
            output_dir=str(output),
            self_overview_path=str(self_overview) if self_overview is not None else None,
            pool_overview_path=str(pool_overview),
            thumbnail_path=str(thumbnail_path),
            n_patches=len(coords),
            self_heads=len(self_scores),
            pool_heads=len(pool_scores),
            layer=layer,
        )
