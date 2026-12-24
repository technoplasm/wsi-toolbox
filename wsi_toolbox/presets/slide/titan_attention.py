"""Read TITAN attention rows without materializing additional N-by-N matrices."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class TitanAttention:
    slide_embedding: torch.Tensor
    self_attention: torch.Tensor  # (self heads, patches), in input order
    pool_attention: torch.Tensor  # (pool heads, patches), in input order
    self_cls_attention: torch.Tensor
    pool_cls_attention: torch.Tensor
    layer: int  # zero-based, resolved index


def _attention_row(q: torch.Tensor, k: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    # SDPA accumulates in float32 for half-precision inputs as well.
    logits = (q.float() @ k.float().transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    if bias is not None:
        logits = logits + bias.float()
    return logits.softmax(dim=-1)[0, :, 0].detach().cpu()


@torch.inference_mode()
def extract_titan_attention(
    model,
    features: torch.Tensor,
    coords: torch.Tensor,
    patch_size: int,
    layer: int = -1,
) -> TitanAttention:
    """Return CLS self-attention and the single-query contrastive pooler's weights.

    Inputs describe one slide, with shapes (N, D) and (N, 2). Raw probabilities
    retain the CLS mass; patch probabilities therefore need not sum to one.
    Hooks only observe inputs: the model's normal forward and output are unchanged.
    """
    if model.training:
        raise ValueError("TITAN attention extraction requires model.eval()")
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("features must be a nonempty (N, D) tensor")
    if coords.shape != (features.shape[0], 2) or patch_size <= 0:
        raise ValueError("coords must have shape (N, 2), and patch_size must be positive")
    if not torch.isfinite(features).all() or not torch.isfinite(coords).all():
        raise ValueError("features and coordinates must be finite")
    if not features.ne(0).any(dim=1).all():
        raise ValueError("All-zero patch features are removed as background by TITAN; remove these rows first")

    grid = torch.div(coords - coords.min(dim=0).values, patch_size, rounding_mode="floor").long()
    flat = grid[:, 0] * (grid[:, 1].max() + 1) + grid[:, 1]
    if torch.unique(flat).numel() != features.shape[0]:
        raise ValueError("Multiple patches occupy the same TITAN grid cell")
    # TITAN flattens its (x, y) grid, which can differ from input patch order.
    inverse_order = torch.argsort(torch.argsort(flat)).cpu()

    vision = model.vision_encoder
    blocks = vision.blocks.modules_list
    if not -len(blocks) <= layer < len(blocks):
        raise ValueError(f"layer must be between {-len(blocks)} and {len(blocks) - 1}")
    layer %= len(blocks)
    if vision.attn_pool_type != "parallel":
        raise ValueError("Patch attention requires TITAN's parallel attentional poolers")
    pool = vision.attn_pool_contrastive
    if pool.query.shape[0] != 1 or pool.attn.in_proj_weight is None:
        raise ValueError("Expected a single-query contrastive pooler with shared Q/K/V input dimensions")

    captured = {}

    def capture_self(attn, args, kwargs):
        x = args[0]
        batch, tokens, dim = x.shape
        q_bias = None if attn.qkv.bias is None else attn.qkv.bias[:dim]
        k_bias = None if attn.qkv.bias is None else attn.qkv.bias[dim : 2 * dim]
        q = F.linear(x[:, :1], attn.qkv.weight[:dim], q_bias)
        k = F.linear(x, attn.qkv.weight[dim : 2 * dim], k_bias)
        q = q.reshape(batch, 1, attn.num_heads, dim // attn.num_heads).transpose(1, 2)
        k = k.reshape(batch, tokens, attn.num_heads, dim // attn.num_heads).transpose(1, 2)
        q, k = attn.q_norm(q), attn.k_norm(k)
        bias = kwargs.get("attn_bias", args[1] if len(args) > 1 else None)
        captured["self"] = _attention_row(q, k, None if bias is None else bias[:, :, :1, :])

    def capture_pool(attn, args):
        query, key = args[:2]  # (queries, batch, dim), (tokens, batch, dim)
        dim = attn.embed_dim
        q_bias = None if attn.in_proj_bias is None else attn.in_proj_bias[:dim]
        k_bias = None if attn.in_proj_bias is None else attn.in_proj_bias[dim : 2 * dim]
        q = F.linear(query, attn.in_proj_weight[:dim], q_bias)
        k = F.linear(key, attn.in_proj_weight[dim : 2 * dim], k_bias)
        q = q.reshape(query.shape[0], 1, attn.num_heads, dim // attn.num_heads).permute(1, 2, 0, 3)
        k = k.reshape(key.shape[0], 1, attn.num_heads, dim // attn.num_heads).permute(1, 2, 0, 3)
        captured["pool"] = _attention_row(q, k)

    handles = []
    try:
        handles.append(blocks[layer].attn.register_forward_pre_hook(capture_self, with_kwargs=True))
        handles.append(pool.attn.register_forward_pre_hook(capture_pool))
        embedding = model.encode_slide_from_patch_features(features.unsqueeze(0), coords.unsqueeze(0), patch_size)
    finally:
        for handle in handles:
            handle.remove()

    for name, weights in captured.items():
        if weights.shape[1] != features.shape[0] + 1:
            raise RuntimeError(f"Unexpected {name} token count: {weights.shape[1]}")
    if set(captured) != {"self", "pool"}:
        raise RuntimeError("TITAN did not execute the expected attention modules")
    return TitanAttention(
        slide_embedding=embedding,
        self_attention=captured["self"][:, 1:][:, inverse_order],
        pool_attention=captured["pool"][:, 1:][:, inverse_order],
        self_cls_attention=captured["self"][:, 0],
        pool_cls_attention=captured["pool"][:, 0],
        layer=layer,
    )
