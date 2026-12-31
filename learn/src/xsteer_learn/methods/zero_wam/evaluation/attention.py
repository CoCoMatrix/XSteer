"""Evaluate the core's original ICL mask predicates using dense SDPA."""
import torch
from torch.nn.functional import scaled_dot_product_attention


def exact_mask(predicate, batch, heads, queries, keys, *, device, **kwargs):
    if batch != 1 or heads != 1:
        raise ValueError("Expected a shared token mask")
    row = torch.arange(queries, device=device)[:, None]
    col = torch.arange(keys, device=device)[None, :]
    zero = row.new_zeros(())
    return predicate(zero, zero, row, col)


def masked_sdpa(query, key, value, *, cross_attention, block_mask):
    if block_mask is None:
        raise ValueError("Missing ICL attention mask")
    return scaled_dot_product_attention(
        query.transpose(1, 2).to(value.dtype), key.transpose(1, 2).to(value.dtype),
        value.transpose(1, 2), attn_mask=block_mask,
    ).transpose(1, 2)


def install(icl_model):
    icl_model.create_block_mask = exact_mask
    icl_model._compiled_create_block_mask = exact_mask
    icl_model.ICLAttentionBackend.apply = staticmethod(masked_sdpa)
