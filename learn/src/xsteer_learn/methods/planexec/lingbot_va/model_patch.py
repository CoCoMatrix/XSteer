"""Prefix images for LingBot-VA: steering images placed at the very front of the context.

LingBot-VA trains on one packed sequence per sample:
    [noisy video | clean video | noisy action | clean action]
with a block-causal flex-attention mask over latent frames (chunked) and a random window.
We append a fifth group, the prefix: P images (g1 canvases, goal image ...) each VAE-encoded
as one clean latent frame at the head camera's resolution.

- Every token of a sample may attend to its prefix tokens, regardless of causality and of
  the attention window: the prefix is the instruction, always in context.
- Prefix tokens attend only to prefix tokens (bidirectionally), so they act as a fixed
  prefix and can be computed once into the KV cache at inference.
- RoPE: prefix image i gets frame index i - P (before video frame 0) and the spatial
  indices of the head camera inside the T-shape latent (rows below the wrist strip), so a
  mark lines up with the place it marks in the head view.
- Timestep 0 with the video condition embedder (it is clean); no loss on the prefix.
- Text cross-attention is unchanged.

P may be 0 (no canvas, or dropped): the model then reduces to upstream LingBot-VA exactly.
`install()` replaces WanTransformer3DModel.forward_train of the imported upstream module.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange

PREFIX_NOISE_ID = 2


def prefix_grid_id(num, height, width, h_offset, patch_size=(1, 2, 2)):
    """[4, num*h*w] grid ids (f, h, w, t) of prefix tokens, in patch units."""
    h, w = height // patch_size[1], width // patch_size[2]
    ff, hh, ww = torch.meshgrid(
        torch.arange(num) - num, torch.arange(h) + h_offset, torch.arange(w), indexing="ij"
    )
    grid = torch.stack([ff, hh, ww]).flatten(1).float()
    return torch.cat([grid, torch.zeros_like(grid[:1])], dim=0)


def token_ids(latent_shape, action_shape, prefix_shape, padded_length, chunk_size, patch_size):
    """(seq_ids, frame_ids, noise_ids) per token, in the order of forward_train's sequence."""
    B, _, L_F, L_H, L_W = latent_shape
    _, _, A_F, A_H, A_W = action_shape
    _, _, P_F, P_H, P_W = prefix_shape
    ph, pw = L_H // patch_size[1], L_W // patch_size[2]
    lat_seq = (
        torch.arange(B)[:, None, None, None].expand(-1, L_F // patch_size[0], ph, pw).flatten()
    )
    act_seq = torch.arange(B)[:, None, None, None].expand(-1, A_F, A_H, A_W).flatten()
    pre_seq = (
        torch.arange(B)[:, None, None, None]
        .expand(-1, P_F, P_H // patch_size[1], P_W // patch_size[2])
        .flatten()
    )
    seq_ids = torch.cat([lat_seq] * 2 + [act_seq] * 2 + [pre_seq])
    lat_f = torch.arange(L_F)[None, :, None, None].expand(B, -1, ph, pw).flatten()
    act_f = torch.arange(A_F)[None, :, None, None].expand(B, -1, A_H, A_W).flatten()
    frame_ids = torch.cat(
        [lat_f // chunk_size * 2] * 2
        + [act_f // chunk_size * 2 + 1] * 2
        + [torch.full_like(pre_seq, -1)]
    )
    noise_ids = torch.cat(
        [
            torch.zeros_like(lat_f),
            torch.ones_like(lat_f),
            torch.zeros_like(act_f),
            torch.ones_like(act_f),
            torch.full_like(pre_seq, PREFIX_NOISE_ID),
        ]
    )
    pad = lambda x: F.pad(x, (0, padded_length), value=-1).long()  # noqa: E731
    return pad(seq_ids), pad(frame_ids), pad(noise_ids)


def prefix_mask_mod(seq_ids, frame_ids, noise_ids, window_size):
    """Upstream LingBot-VA mask, OR "key is a prefix token", within one sample."""
    from torch.nn.attention.flex_attention import and_masks, or_masks

    def same_seq(b, h, q, kv):
        return (seq_ids[q] == seq_ids[kv]) & (seq_ids[q] >= 0) & (seq_ids[kv] >= 0)

    def causal(b, h, q, kv):
        return frame_ids[kv] <= frame_ids[q]

    def causal_excl(b, h, q, kv):
        return frame_ids[kv] < frame_ids[q]

    def same_block(b, h, q, kv):
        return frame_ids[kv] == frame_ids[q]

    def clean2clean(b, h, q, kv):
        return (noise_ids[q] == 1) & (noise_ids[kv] == 1)

    def noise2clean(b, h, q, kv):
        return (noise_ids[q] == 0) & (noise_ids[kv] == 1)

    def noise2noise(b, h, q, kv):
        return (noise_ids[q] == 0) & (noise_ids[kv] == 0)

    def window(b, h, q, kv):
        return (frame_ids[q] - frame_ids[kv]).abs() <= window_size

    def to_prefix(b, h, q, kv):
        return noise_ids[kv] == PREFIX_NOISE_ID

    upstream = and_masks(
        or_masks(
            and_masks(clean2clean, causal),
            and_masks(noise2clean, causal_excl),
            and_masks(noise2noise, same_block),
        ),
        window,
    )
    return and_masks(or_masks(upstream, to_prefix), same_seq)


def init_mask_with_prefix(
    FlexAttnFunc,
    latent_shape,
    action_shape,
    prefix_shape,
    padded_length,
    chunk_size,
    window_size,
    patch_size,
    device,
):
    """Upstream FlexAttnFunc.init_mask plus the prefix group (see module docstring)."""
    torch._inductor.config.realize_opcount_threshold = 100
    seq_ids, frame_ids, noise_ids = (
        x.to(device)
        for x in token_ids(
            latent_shape, action_shape, prefix_shape, padded_length, chunk_size, patch_size
        )
    )
    mask_mod = prefix_mask_mod(seq_ids, frame_ids, noise_ids, window_size)
    FlexAttnFunc.attention_mask = FlexAttnFunc.compiled_create_block_mask(
        mask_mod, 1, 1, len(seq_ids), len(seq_ids), device=device, _compile=True
    )

    B = latent_shape[0]
    text_seq_ids = torch.arange(B)[:, None].expand(-1, 512).flatten().long().to(device)

    def cross(b, h, q, kv):
        return (seq_ids[q] == text_seq_ids[kv]) & (seq_ids[q] >= 0) & (text_seq_ids[kv] >= 0)

    FlexAttnFunc.cross_attention_mask = FlexAttnFunc.compiled_create_block_mask(
        cross, 1, 1, len(seq_ids), len(text_seq_ids), device=device, _compile=True
    )


def make_forward_train(FlexAttnFunc):
    def forward_train(self, input_dict):
        """Upstream forward_train with the prefix group appended (see module docstring)."""
        bf16 = torch.bfloat16
        latent_dict, action_dict = input_dict["latent_dict"], input_dict["action_dict"]
        prefix = input_dict["prefix_dict"]
        for d in (latent_dict, action_dict):
            d["noisy_latents"] = d["noisy_latents"].to(bf16)
            d["latent"] = d["latent"].to(bf16)
        prefix_latent = prefix["latent"].to(bf16)  # B C P h w
        batch_size = latent_dict["noisy_latents"].shape[0]

        lat_h = self._input_embed(latent_dict["noisy_latents"], "latent").flatten(0, 1)[None]
        act_h = self._input_embed(action_dict["noisy_latents"], "action").flatten(0, 1)[None]
        text_h = self._input_embed(latent_dict["text_emb"], "text").flatten(0, 1)[None]
        cond_lat_h = self._input_embed(latent_dict["latent"], "latent").flatten(0, 1)[None]
        cond_act_h = self._input_embed(action_dict["latent"], "action").flatten(0, 1)[None]
        pre_h = self._input_embed(prefix_latent, "latent").flatten(0, 1)[None]
        hidden = torch.cat([lat_h, cond_lat_h, act_h, cond_act_h, pre_h], dim=1)

        lat_grid = latent_dict["grid_id"].permute(1, 0, 2).flatten(1)[None]
        act_grid = action_dict["grid_id"].permute(1, 0, 2).flatten(1)[None]
        pre_grid = prefix["grid_id"].permute(1, 0, 2).flatten(1)[None]
        rotary = self.rope(torch.cat([lat_grid] * 2 + [act_grid] * 2 + [pre_grid], dim=2))[
            :, :, None
        ]

        lat_t = torch.cat(
            [latent_dict["timesteps"].flatten(0, 1), latent_dict["cond_timesteps"].flatten(0, 1)]
        )[None]
        act_t = torch.cat(
            [action_dict["timesteps"].flatten(0, 1), action_dict["cond_timesteps"].flatten(0, 1)]
        )[None]
        H, W = latent_dict["noisy_latents"].shape[-2:]
        lat_temb, lat_proj = self._time_embed(lat_t, H, W, dtype=hidden.dtype, action_mode=False)
        act_temb, act_proj = self._time_embed(
            act_t, *action_dict["noisy_latents"].shape[-2:], dtype=hidden.dtype, action_mode=True
        )
        temb, proj = [lat_temb, act_temb], [lat_proj, act_proj]
        if pre_h.shape[1]:
            pre_t = torch.zeros(1, batch_size * prefix_latent.shape[2], device=hidden.device)
            pre_temb, pre_proj = self._time_embed(
                pre_t, *prefix_latent.shape[-2:], dtype=hidden.dtype, action_mode=False
            )
            temb.append(pre_temb)
            proj.append(pre_proj)
        temb, proj = torch.cat(temb, dim=1), torch.cat(proj, dim=1)

        total = hidden.shape[1]
        pad = (128 - total % 128) % 128
        hidden = F.pad(hidden, (0, 0, 0, pad))
        rotary = F.pad(rotary, (0, 0, 0, 0, 0, pad))
        temb = F.pad(temb, (0, 0, 0, pad))
        proj = F.pad(proj, (0, 0, 0, 0, 0, pad))
        split = [
            lat_h.shape[1],
            cond_lat_h.shape[1],
            act_h.shape[1],
            cond_act_h.shape[1],
            pre_h.shape[1],
            pad,
        ]

        init_mask_with_prefix(
            FlexAttnFunc,
            latent_dict["noisy_latents"].shape,
            action_dict["noisy_latents"].shape,
            prefix_latent.shape,
            pad,
            input_dict["chunk_size"],
            input_dict["window_size"],
            self.patch_size,
            hidden.device,
        )

        for block in self.blocks:
            hidden = block(hidden, text_h, proj, rotary, update_cache=False)
        table = self.scale_shift_table[None] + temb[:, :, None, ...]
        shift, scale = rearrange(table, "b l n c -> b n l c").chunk(2, dim=1)
        shift, scale = shift.to(hidden.device).squeeze(1), scale.to(hidden.device).squeeze(1)
        hidden = (self.norm_out(hidden.float()) * (1.0 + scale) + shift).type_as(hidden)
        lat_out, _, act_out, _, _, _ = torch.split(hidden, split, dim=1)
        lat_out = rearrange(
            self.proj_out(lat_out),
            "1 (b l) (n c) -> b (l n) c",
            n=math.prod(self.patch_size),
            b=batch_size,
        )
        act_out = rearrange(self.action_proj_out(act_out), "1 (b l) c -> b l c", b=batch_size)
        return lat_out, act_out

    return forward_train


def install(model_module):
    """Patch upstream `modules.model` (imported with wan_va/ on sys.path)."""
    model_module.WanTransformer3DModel.forward_train = make_forward_train(model_module.FlexAttnFunc)
