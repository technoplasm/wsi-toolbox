"""transformers 5.x shims for the slide models' HF remote code (TITAN, FEATHER), written for transformers 4.x.

Applied once per process, only when a module that loads such a model is used.
"""

import logging

import torch
from transformers import modeling_utils

logger = logging.getLogger(__name__)

_applied = False


def apply_remote_code_compat_patches() -> None:
    """Apply transformers 5.x compatibility shims for 4.x-style remote code.

    The shims are idempotent and broadly benign:
    - Tensor.item() returns 0.0 on meta tensors instead of raising. TITAN's
      VisionTransformer.__init__ calls .item() on torch.linspace results while
      transformers' from_pretrained runs the constructor under meta context.
    - PreTrainedModel.all_tied_weights_keys defaults to {}; transformers 5.x
      reads this attribute during finalize but 4.x-style code that skips
      post_init() never defines it.
    """
    global _applied
    if _applied:
        return

    _orig_item = torch.Tensor.item

    def _safe_item(self):
        if self.device.type == "meta":
            return 0.0
        return _orig_item(self)

    torch.Tensor.item = _safe_item

    cls = modeling_utils.PreTrainedModel
    cls.mark_tied_weights_as_initialized = lambda *a, **kw: None
    cls.all_tied_weights_keys = {}

    _applied = True
    logger.debug("Applied transformers 5.x compat patches for slide-model remote code")
