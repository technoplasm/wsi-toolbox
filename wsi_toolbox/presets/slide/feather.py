"""MIL-Lab's pretrained FEATHER-24K slide encoders, loaded from official HF models."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from torch import nn
from transformers import AutoModel

from ._compat import apply_remote_code_compat_patches


@dataclass(frozen=True)
class FeatherPreset:
    hub_id: str
    feature_dim: int


FEATHER_PRESETS = {
    "feather-conch15": FeatherPreset("MahmoodLab/abmil.base.conch_v15.pc108-24k", 768),
    "feather-uni": FeatherPreset("MahmoodLab/abmil.base.uni.pc108-24k", 1024),
    "feather-uni2": FeatherPreset("MahmoodLab/abmil.base.uni_v2.pc108-24k", 1536),
}


class FeatherSlideEncoder(nn.Module):
    """Expose MIL-Lab's pre-classifier slide feature through the slide preset API.

    Coordinates are unused by ABMIL. Calling forward_features directly avoids
    returning logits from an untrained downstream classification head.
    """

    def __init__(self, model: nn.Module, feature_dim: int):
        super().__init__()
        self.model = model
        self.feature_dim = feature_dim
        self.config = model.config
        if self.config.in_dim != feature_dim:
            raise ValueError(
                f"FEATHER model expects {self.config.in_dim} input dimensions, preset expects {feature_dim}"
            )

    @torch.inference_mode()
    def _forward_features(self, features, return_attention=False):
        if features.ndim == 2:
            features = features.unsqueeze(0)
        if features.ndim != 3 or not features.shape[1] or features.shape[-1] != self.feature_dim:
            raise ValueError(f"Expected nonempty FEATHER input (B, N, {self.feature_dim}), got {tuple(features.shape)}")
        if not torch.isfinite(features).all():
            raise ValueError("FEATHER input features must be finite")
        slide_features, log_dict = self.model.forward_features(features, return_attention=return_attention)
        expected = (features.shape[0], self.config.embed_dim)
        if slide_features.shape != expected:
            raise RuntimeError(f"Expected FEATHER slide features {expected}, got {tuple(slide_features.shape)}")
        if not torch.isfinite(slide_features).all():
            raise RuntimeError("FEATHER returned non-finite slide features")
        return slide_features, log_dict

    def encode_slide_from_patch_features(self, features, coords=None, patch_size_lv0=None):
        slide_features, _ = self._forward_features(features)
        return slide_features

    @torch.inference_mode()
    def encode_slide_with_attention(self, features):
        """Return the embedding and the ABMIL pooling weights, (B, 1, N) in input patch order (sum to 1 over N).

        MIL-Lab's log_dict['attention'] holds the logits before the softmax. FEATHER has one pooling head and no
        CLS token.
        """
        slide_features, log_dict = self._forward_features(features, return_attention=True)
        logits = log_dict.get("attention")
        expected = (slide_features.shape[0], 1, features.shape[-2])
        if not isinstance(logits, torch.Tensor) or logits.shape != expected:
            raise RuntimeError(f"Expected FEATHER attention logits {expected}")
        return slide_features, logits.float().softmax(dim=-1)


def create_feather_model(preset: str):
    spec = FEATHER_PRESETS[preset]
    # Official MIL-Lab provides these models through Hugging Face AutoModel, so
    # the MIL-Lab package itself is not a dependency.
    # Its custom model uses the same Transformers 4.x initialization conventions
    # as TITAN, including the absence of post_init().
    apply_remote_code_compat_patches()
    # Transformers 4.x turns a remote repo's dots into Python package separators,
    # breaking imports such as `.mil_template` in `abmil.base.*`. A local HF
    # snapshot uses its dot-free commit directory as the dynamic package name.
    # Fetch config, code and weights together so they share the same revision.
    snapshot = Path(
        snapshot_download(
            spec.hub_id,
            allow_patterns=["*.json", "*.py", "*.safetensors", "*.bin"],
        )
    )
    model, loading_info = AutoModel.from_pretrained(
        str(snapshot),
        trust_remote_code=True,
        num_classes=0,
        local_files_only=True,
        output_loading_info=True,
    )
    problems = {
        key: loading_info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    }
    # Official checkpoints can retain the PC-108 classification head. We request
    # num_classes=0 and use only forward_features, so exactly these unused keys
    # are expected. Missing backbone weights and all other discrepancies fail.
    unused_classifier_keys = {"model.classifier.weight", "model.classifier.bias"}
    problems["unexpected_keys"] = [
        key for key in problems["unexpected_keys"] or [] if key not in unused_classifier_keys
    ]
    if any(problems.values()):
        raise RuntimeError(f"Incomplete FEATHER checkpoint for '{spec.hub_id}': {problems}")
    # from_pretrained keeps the checkpoint's dtype; the features come in float32 (as for the other slide presets)
    return FeatherSlideEncoder(model.float(), spec.feature_dim)


def aggregate(model: FeatherSlideEncoder, features: torch.Tensor, coords: torch.Tensor, patch_size_lv0: int):
    """Run FEATHER's slide-level aggregation: (B, N, D) features -> (B, 512). Coordinates are ignored."""
    return model.encode_slide_from_patch_features(features, coords, patch_size_lv0)


def aggregate_with_attention(
    model: FeatherSlideEncoder, features: torch.Tensor, coords: torch.Tensor, patch_size_lv0: int, layer: int
) -> tuple[torch.Tensor, dict[str, np.ndarray], dict[str, int]]:
    """``aggregate_slide_with_attention`` for FEATHER (``coords``, ``patch_size_lv0`` and ``layer`` are unused)."""
    slide_features, weights = model.encode_slide_with_attention(features)
    return slide_features, {"pool_attention": weights[0].cpu().numpy()}, {}
