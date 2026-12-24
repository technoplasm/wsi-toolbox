"""Data-building subcommands: cache, extract, aggregate."""

import logging
import os
from pathlib import Path

from pydantic_autocli import param

from .. import commands
from ..encoder import ACCEL_NAMES
from ..presets.slide import resolve_tile_model
from ..utils.white import create_white_detector
from ..wsi_files import WSI_EXTENSIONS, resolve_h5_path
from ._base import CommonArgs

logger = logging.getLogger(__name__)


class PipelineMixin:
    """Data-building subcommands gathered into a single mixin."""

    # ----- cache -----
    class CacheArgs(CommonArgs):
        input_path: str = param(..., l="--in", s="-i")
        output_path: str = param("", l="--out", s="-o")
        patch_size: int = param(256, s="-S")
        target_mpp: float = param(0.5, l="--mpp", description="Target mpp")
        rows_per_read: int = param(4, l="--rows", description="Rows per read")
        overwrite: bool = param(False, s="-O")
        engine: str = param("auto", choices=["auto", "openslide", "tifffile"])
        detect_white: list[str] = param(
            [], l="--detect-white", s="-w", description="White detection: method threshold (e.g., 'ptp 0.9')"
        )

    def run_cache(self, a: CacheArgs):
        """Split a WSI into patches and store them in an HDF5 file."""
        output_path = a.output_path

        if not output_path:
            base, _ext = os.path.splitext(a.input_path)
            output_path = base + ".h5"

        d = os.path.dirname(output_path)
        if d:
            os.makedirs(d, exist_ok=True)

        white_method, white_threshold = self._parse_white_detect(a.detect_white)
        white_detector = create_white_detector(white_method, white_threshold)

        print(f"Input: {a.input_path}")
        print(f"Output: {output_path}")
        print(f"Target mpp: {a.target_mpp}")
        print(
            f"White detection: {white_method} "
            f"(threshold: {white_threshold if white_threshold is not None else 'default'})"
        )

        cmd = commands.CacheCommand(
            patch_size=a.patch_size,
            target_mpp=a.target_mpp,
            rows_per_read=a.rows_per_read,
            engine=a.engine,
            overwrite=a.overwrite,
            white_detector=white_detector,
        )
        result = cmd(a.input_path, output_path, on_progress=self.sink)

        if not result.skipped:
            print(f"done: {result.patch_count} patches (mpp={result.mpp:.4f}, level={result.level_used})")

    # ----- extract -----
    class ExtractArgs(CommonArgs):
        input_path: str = param(..., l="--in", s="-i", description="WSI file or HDF5 file")
        output_path: str = param("", l="--out", s="-o", description="Output HDF5 path (for WSI input)")
        batch_size: int = param(512, s="-B")
        overwrite: bool = param(False, s="-O")
        outputs: str = param(
            "",
            l="--outputs",
            description="Comma-separated outputs: cls, latent (with cls), or a preset head: conch15's proj "
            "(-> {model}_768), virchow/virchow2's concat (-> {model}_2560). Empty = the preset's default (cls)",
        )
        with_latent_features: bool = param(False, s="-L", description="Deprecated: same as adding latent to --outputs")
        patch_size: int = param(256, s="-S", description="Patch size")
        target_mpp: float = param(0.5, l="--mpp", description="Target mpp")
        prefetch: int = param(2, l="--prefetch", description="Batches to prefetch (0 to disable)")
        read_workers: int = param(
            0, l="--read-workers", description="WSI read threads (0 = min(4, CPUs/2), 1 = single-threaded)"
        )
        accel: str = param(
            "none",
            l="--accel",
            choices=list(ACCEL_NAMES),
            description="Model acceleration: none (eager), compile (torch.compile), graphs (+ CUDA graphs)",
        )

    def run_extract(self, a: ExtractArgs):
        """Extract patch features with a foundation model preset."""
        input_path = Path(a.input_path)
        ext = input_path.suffix.lower()
        is_wsi = ext in WSI_EXTENSIONS

        if is_wsi:
            wsi_path = a.input_path
            h5_path = a.output_path if a.output_path else str(input_path.with_suffix(".h5"))
        else:
            wsi_path = None
            h5_path = a.input_path

        model = a.model if a.model else self.preset
        cmd = commands.FeatureExtractionCommand(
            model=model,
            preset=self.preset,
            device=self.device,
            batch_size=a.batch_size,
            with_latent=a.with_latent_features,
            outputs=[o.strip() for o in a.outputs.split(",") if o.strip()] or None,
            overwrite=a.overwrite,
            patch_size=a.patch_size,
            target_mpp=a.target_mpp,
            prefetch=a.prefetch,
            read_workers=a.read_workers or None,
            accel=a.accel,
        )
        result = cmd(h5_path, wsi_path=wsi_path, on_progress=self.sink)

        if not result.skipped:
            logger.info(f"Feature extraction complete: {result.summary()}")

    # ----- aggregate -----
    class AggregateArgs(CommonArgs):
        input_path: str = param(..., l="--in", s="-i", description="HDF5 or WSI file path")
        slide_preset: str = param(
            "titan",
            l="--slide-preset",
            description="Slide-level aggregator preset: titan (conch15 proj), prism (virchow concat), "
            "feather-conch15 (conch15 proj), feather-uni (uni), feather-uni2 (uni2)",
        )
        overwrite: bool = param(False, s="-O")
        with_attention: bool = param(False, description="Also save the attention over the patches (titan, feather-*)")
        attention_layer: int = param(-1, description="TITAN layer for --with-attention (zero-based; -1: last)")

    def run_aggregate(self, a: AggregateArgs):
        """Run a slide-level aggregator (TITAN, PRISM, FEATHER) on tile features."""
        hdf5_path = resolve_h5_path(a.input_path)
        tile_model = resolve_tile_model(
            hdf5_path,
            a.slide_preset,
            explicit=a.model if a.model else None,
        )
        cmd = commands.AggregateCommand(
            slide_preset=a.slide_preset,
            tile_model=tile_model,
            device=self.device,
            overwrite=a.overwrite,
            with_attention=a.with_attention,
            attention_layer=a.attention_layer,
        )
        result = cmd(hdf5_path, on_progress=self.sink)
        if result.skipped:
            print(f"⊘ Skipped (already exists): {result.target_path}")
        else:
            print(f"✓ Aggregated {result.n_patches} patches → {result.target_path}")
        print(f"  slide_preset: {result.slide_preset}")
        print(f"  tile_model:   {result.tile_model}")
        print(f"  feature_dim:  {result.feature_dim}")
        if result.attention_path:
            print(f"  attention:    {result.attention_path}")
