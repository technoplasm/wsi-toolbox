"""Slide-level aggregation command.

Loads tile features+coordinates from a tile-preset group and runs a slide-level
aggregator (TITAN, PRISM, FEATHER) to produce one vector per WSI. Writes the result to:

    {tile_model}/aggregates/{slide_preset}/feature

With ``with_attention=True`` the raw attention and the coordinates it belongs to are saved in the sibling ``attention``
group, from the same forward pass. Nothing is rendered here (see ``PreviewAttentionCommand``).
"""

import logging
from collections.abc import Callable

import h5py
import numpy as np
import torch
from pydantic import BaseModel

from ..common import resolve_devices
from ..presets.slide import SLIDE_PRESET_NAMES, aggregate_slide, check_tile_source, create_slide_preset_model
from ..presets.slide.titan_attention import extract_titan_attention
from ..progress import UNSET, ProgressSink, Reporter, Unset
from ..utils import safe_del
from ._base import make_reporter

logger = logging.getLogger(__name__)


class AggregateResult(BaseModel):
    slide_preset: str
    tile_model: str
    target_path: str
    feature_dim: int
    n_patches: int
    skipped: bool = False
    attention_path: str | None = None
    attention_layer: int | None = None


class AggregateCommand:
    """Run a slide-level aggregator on tile features in an HDF5 file."""

    def __init__(
        self,
        slide_preset: str,
        tile_model: str,
        device: str | None = None,
        overwrite: bool = False,
        with_attention: bool = False,
        attention_layer: int = -1,
    ):
        """
        Args:
            slide_preset: Slide aggregator preset ("titan", "prism", "feather-conch15", "feather-uni", "feather-uni2")
            tile_model: HDF5 storage key for the tile features to aggregate.
                Resolve compatibility/availability at the call site (see
                ``wsi_toolbox.presets.slide.resolve_tile_model``).
            device: Inference device. None uses global default.
            overwrite: Replace existing slide feature if present.
            with_attention: Save the attention over the patches as well (TITAN, FEATHER).
            attention_layer: TITAN self-attention layer (zero-based; -1 is the last one).
        """
        if slide_preset not in SLIDE_PRESET_NAMES:
            raise ValueError(f"Unknown slide preset: {slide_preset}. Must be one of {SLIDE_PRESET_NAMES}")
        if with_attention and slide_preset != "titan" and not slide_preset.startswith("feather-"):
            raise ValueError(f"with_attention is not supported by slide preset '{slide_preset}'")
        if attention_layer != -1 and (not with_attention or slide_preset != "titan"):
            raise ValueError("attention_layer is only applicable to TITAN with with_attention=True")
        self.slide_preset = slide_preset
        self.tile_model = tile_model
        self.with_attention = with_attention
        self.attention_layer = attention_layer
        self.device = device
        self.overwrite = overwrite

    def __call__(
        self,
        hdf5_path: str,
        *,
        on_progress: ProgressSink | None | Unset = UNSET,
        should_cancel: Callable[[], bool] | None = None,
    ) -> AggregateResult:
        """
        Progress phases: "Loading features" -> "Initializing model" -> "Aggregating" -> "Writing".

        Args:
            hdf5_path: Path to HDF5 file
            on_progress: Progress sink. Not given -> ``defaults.progress``; None -> silent.
            should_cancel: Polled at phase boundaries; True raises ``Cancelled``.
        """
        reporter = make_reporter(on_progress, should_cancel)
        with reporter:
            return self._run(hdf5_path, reporter)

    def _saved_attention(self, f: h5py.File, path: str) -> tuple[bool, int | None]:
        """``(usable, layer)`` of the attention already in the file.

        Raises:
            ValueError: it was computed with another layer than the one asked for.
        """
        if path not in f:
            return False, None
        saved = f[path]
        required = {"coordinates", "pool_attention"}
        if self.slide_preset == "titan":
            required |= {"self_attention", "self_cls_attention", "pool_cls_attention"}
        else:
            required |= {"pool_attention_logits"}
        if not required <= set(saved) or "patch_size" not in saved.attrs:
            return False, None
        layer = None
        if self.slide_preset == "titan":
            layer = int(saved.attrs["layer"])
            if self.attention_layer not in (int(saved.attrs["requested_layer"]), layer):
                raise ValueError("Saved attention uses another layer; use overwrite=True (CLI: --overwrite)")
        return True, layer

    def _aggregate_with_attention(self, model, features, coords, patch_size_lv0: int):
        """``(slide embedding (1, D), {dataset name: array}, resolved TITAN layer)`` from one forward pass."""
        if self.slide_preset == "titan":
            result = extract_titan_attention(model, features[0], coords[0], patch_size_lv0, layer=self.attention_layer)
            names = ("self_attention", "pool_attention", "self_cls_attention", "pool_cls_attention")
            return result.slide_embedding, {name: getattr(result, name).numpy() for name in names}, result.layer
        slide_emb, logits, weights = model.encode_slide_with_attention(features)
        scores = {
            "pool_attention": weights[0].float().cpu().numpy(),
            "pool_attention_logits": logits[0].float().cpu().numpy(),
        }
        return slide_emb, scores, None

    def _run(self, hdf5_path: str, reporter: Reporter) -> AggregateResult:
        target_path = f"{self.tile_model}/aggregates/{self.slide_preset}/feature"
        attention_path = f"{self.tile_model}/aggregates/{self.slide_preset}/attention"
        attention_layer = None

        # 1. Load inputs and check skip
        reporter.phase("Loading features")
        with h5py.File(hdf5_path, "r") as f:
            tile_grp = f.get(self.tile_model)
            if tile_grp is None or "features" not in tile_grp:
                raise RuntimeError(f"Tile model '{self.tile_model}' not found or has no features in {hdf5_path}")

            complete = not self.overwrite and target_path in f
            if complete and self.with_attention:
                complete, attention_layer = self._saved_attention(f, attention_path)
            if complete:
                existing = f[target_path]
                logger.info(f"Aggregate already exists at {target_path}, skipping")
                return AggregateResult(
                    slide_preset=self.slide_preset,
                    tile_model=self.tile_model,
                    target_path=target_path,
                    feature_dim=int(existing.shape[-1]),
                    n_patches=int(tile_grp["features"].shape[0]),
                    skipped=True,
                    attention_path=attention_path if self.with_attention else None,
                    attention_layer=attention_layer,
                )

            check_tile_source(tile_grp, self.slide_preset)
            features = tile_grp["features"][:]
            coords = tile_grp["coordinates"][:]
            patch_size_lv0 = int(tile_grp.attrs["patch_size"])
            geometry = {key: tile_grp.attrs[key] for key in ("mpp", "level_used") if key in tile_grp.attrs}

        logger.info(
            f"Aggregating {features.shape[0]} patches (D={features.shape[1]}) "
            f"with slide preset '{self.slide_preset}', patch_size_lv0={patch_size_lv0}"
        )

        # 2. Load slide aggregator (single device; multi-GPU spec uses the first)
        reporter.phase("Initializing model")
        device = resolve_devices(self.device)[0]
        logger.info(f"Using device: {device}")

        model = create_slide_preset_model(self.slide_preset).to(device).eval()

        # 3. Run aggregation
        reporter.phase("Aggregating")
        feat_t = torch.from_numpy(features).float().unsqueeze(0).to(device)
        coord_t = torch.from_numpy(coords).long().unsqueeze(0).to(device)

        with torch.inference_mode():
            if self.with_attention:
                slide_emb, scores, attention_layer = self._aggregate_with_attention(
                    model, feat_t, coord_t, patch_size_lv0
                )
            else:
                slide_emb = aggregate_slide(self.slide_preset, model, feat_t, coord_t, patch_size_lv0)
        slide_emb_np = slide_emb.squeeze(0).cpu().numpy().astype(np.float32)

        # 4. Cleanup
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        # 5. Write
        reporter.phase("Writing")
        with h5py.File(hdf5_path, "a") as f:
            # The embedding and the attention always come from one forward pass: neither outlives the other
            safe_del(f, target_path)
            safe_del(f, attention_path)
            f.create_dataset(target_path, data=slide_emb_np)
            if self.with_attention:
                saved = f.create_group(attention_path)
                for key, values in {**scores, "coordinates": coords}.items():
                    saved.create_dataset(key, data=values)
                saved.attrs.update(
                    patch_size=patch_size_lv0,
                    **geometry,
                )
                if self.slide_preset == "titan":
                    saved.attrs.update(layer=attention_layer, requested_layer=self.attention_layer)

        logger.info(f"Wrote {target_path} (D={slide_emb_np.shape[-1]})")

        return AggregateResult(
            slide_preset=self.slide_preset,
            tile_model=self.tile_model,
            target_path=target_path,
            feature_dim=int(slide_emb_np.shape[-1]),
            n_patches=int(features.shape[0]),
            attention_path=attention_path if self.with_attention else None,
            attention_layer=attention_layer,
        )
