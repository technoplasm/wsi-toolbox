"""
TITAN slide-level aggregator (MahmoodLab/TITAN).

Wraps the HuggingFace remote-code model; the transformers 5.x compatibility patches
(``_compat``) are applied when the model is created.
"""

import torch
from transformers import AutoModel

from ._compat import apply_remote_code_compat_patches

_HUB_ID = "MahmoodLab/TITAN"


def create_titan_model():
    """Load TITAN from the HuggingFace hub. Returns the bare model (no device move, no eval)."""
    apply_remote_code_compat_patches()
    return AutoModel.from_pretrained(_HUB_ID, trust_remote_code=True, low_cpu_mem_usage=False)


def aggregate(
    model,
    features: torch.Tensor,
    coords: torch.Tensor,
    patch_size_lv0: int,
) -> torch.Tensor:
    """Run TITAN's slide-level aggregation.

    Args:
        model: TITAN model (already on the target device, in eval mode)
        features: (N, D) or (B, N, D) tile features (CONCH 1.5, D=768)
        coords:   (N, 2) or (B, N, 2) level-0 (x, y) pixel coordinates
        patch_size_lv0: patch side length in level-0 pixels

    Returns:
        (B, D) slide embedding (B = 1 when features had no batch dim)
    """
    if features.ndim == 2:
        features = features.unsqueeze(0)
    if coords.ndim == 2:
        coords = coords.unsqueeze(0)
    with torch.inference_mode():
        return model.encode_slide_from_patch_features(features, coords, patch_size_lv0)
