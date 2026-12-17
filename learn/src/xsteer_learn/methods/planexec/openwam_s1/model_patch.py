"""Prefix images for OpenWAM (dual_system / joint_self_attn, Wan2.2-TI2V-5B): steering images
placed in front of the context, the rules of the LingBot-VA adapter (lingbot_va/model_patch.py).

Each sample may carry P prefix images (the S2 canvas, goal image ...), each VAE-encoded at the
head camera's slot size (256x320) as one clean latent frame (80 tokens). They join the video
DiT's token sequence after the video tokens: [video | prefix] in the video stream, then the
action stream as usual.

- Every query (video and action) may attend to the prefix tokens of its sample.
- Prefix tokens attend only to prefix tokens (bidirectionally): a fixed instruction.
- RoPE: prefix image i gets frame index i - P (before the observation, which stays at frame
  0 as in pretraining) and the spatial indices of the head camera, which is the top 256 rows
  of the L layout (patch rows 0-7), so a mark lines up with the place it marks.
- Timestep 0 modulation (clean), like the observation frame; removed before the output head,
  so no loss and no change to the video latent shapes, the loss or the clean-frame logic.
- Per-sample validity: a dropped or missing image is padded and masked out (mask (B,1,L,L));
  with no valid prefix in the batch nothing is appended and the model is upstream exactly.

install() patches the imported upstream classes in place:
    BaseWAMArchitecture.prepare_inputs  samples' "prefix_images" -> prefix_latents/prefix_valid
    WanBase.prepare                     append prefix tokens, their t_mod and RoPE
    WanBase.finalize                    drop them before the head
    DualSystemMoTDriver.run_joint_loop / _build_attention_mask   the prefix mask rules
"""

from __future__ import annotations

import dataclasses

import torch

HEAD_PATCH_ROWS_OFFSET = 0  # the head camera is the top of the L layout


# ------------------------------------------------------------------------------ masks


def prefix_mask(base: torch.Tensor, s_video: int, valid: torch.Tensor) -> torch.Tensor:
    """Insert the prefix block after the video tokens of an upstream [Sv+Sa]^2 bool mask.

    valid: (B, P) bool. Returns (B, 1, Sv+N+Sa, Sv+N+Sa) with N = P * tokens_per_image given by
    the caller through valid's expansion (see expand_valid). True = attend.
    """
    B, n_prefix = valid.shape
    s_total = base.shape[0]
    s_action = s_total - s_video
    size = s_video + n_prefix + s_action
    mask = torch.zeros((B, 1, size, size), dtype=torch.bool, device=base.device)
    old = torch.cat([torch.arange(s_video), torch.arange(s_video + n_prefix, size)]).to(base.device)
    mask[:, 0, old[:, None], old[None, :]] = base
    pre = slice(s_video, s_video + n_prefix)
    cols = valid[:, None, None, :]  # (B, 1, 1, N)
    mask[:, :, :, pre] = cols  # every query sees its sample's valid prefix tokens ...
    mask[:, :, pre, :] = False  # ... and prefix queries see only the prefix
    mask[:, :, pre, pre] = cols.expand(B, 1, n_prefix, n_prefix)
    eye = torch.eye(n_prefix, dtype=torch.bool, device=base.device)
    mask[:, :, pre, pre] |= eye & ~valid[:, None, :, None]  # padded rows see themselves (no NaN)
    return mask


def expand_valid(prefix_valid: torch.Tensor, tokens_per_image: int) -> torch.Tensor:
    """(B, P) image validity -> (B, P * tokens_per_image) token validity."""
    return prefix_valid.repeat_interleave(tokens_per_image, dim=1)


# ------------------------------------------------------------------------------- RoPE


def prefix_rope(dit, num_images: int, grid_h: int, grid_w: int, device) -> torch.Tensor:
    """(P*h*w, 1, D) complex RoPE of the prefix: frames -P..-1 (conjugates of rows P..1),
    rows HEAD_PATCH_ROWS_OFFSET.., columns 0.., in the layout of WanBase._rope_freqs_on_device."""
    f_table, h_table, w_table = dit.freqs
    frames = torch.stack([f_table[num_images - i].conj() for i in range(num_images)])
    rows = h_table[HEAD_PATCH_ROWS_OFFSET : HEAD_PATCH_ROWS_OFFSET + grid_h]
    cols = w_table[:grid_w]
    freqs = torch.cat(
        [
            frames.view(num_images, 1, 1, -1).expand(num_images, grid_h, grid_w, -1),
            rows.view(1, grid_h, 1, -1).expand(num_images, grid_h, grid_w, -1),
            cols.view(1, 1, grid_w, -1).expand(num_images, grid_h, grid_w, -1),
        ],
        dim=-1,
    )
    return freqs.reshape(num_images * grid_h * grid_w, 1, -1).to(device)


# -------------------------------------------------------------------------- encoding


def encode_prefix(vb, samples, dtype, device):
    """Samples' "prefix_images" (lists of PIL or None, same length) -> (latents, valid) or None.

    Images go through the video backbone's own preprocess + VAE as one-frame clips, the path
    of the training video frames.
    """
    from openwam.model.video_backbone.wan import encode as wan_encode

    lists = [s.get("prefix_images") or [] for s in samples]
    P = max((len(x) for x in lists), default=0)
    if P == 0 or not any(img is not None for x in lists for img in x):
        return None
    valid = torch.zeros((len(lists), P), dtype=torch.bool)
    clips, where = [], []
    for b, images in enumerate(lists):
        for p, img in enumerate(images):
            if img is not None:
                clips.append(
                    wan_encode.preprocess_video(
                        [img], encoder=vb.video_encoder, dtype=dtype, device=device
                    )
                )
                where.append((b, p))
                valid[b, p] = True
    latents = wan_encode.encode_video(torch.cat(clips, 0), vae=vb.vae, encoder=vb.video_encoder)
    out = torch.zeros(
        (len(lists), latents.shape[1], P, *latents.shape[-2:]), dtype=dtype, device=device
    )
    for (b, p), lat in zip(where, latents, strict=True):
        out[b, :, p] = lat[:, 0].to(dtype)
    return out, valid.to(device)


# ---------------------------------------------------------------------------- patches


def install():
    from openwam.model.architectures.base import BaseWAMArchitecture
    from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver
    from openwam.model.video_backbone.wan.models.dit import sinusoidal_embedding_1d
    from openwam.model.video_backbone.wan_backbone import WanBase

    if getattr(WanBase, "_xsteer_prefix", False):
        return

    prepare_inputs = BaseWAMArchitecture.prepare_inputs

    def prepare_inputs_with_prefix(self, batch):
        samples = [batch] if isinstance(batch, dict) else list(batch)
        inputs = prepare_inputs(self, samples)
        encoded = encode_prefix(self.video_backbone, samples, self.dtype, self.device)
        if encoded is not None:
            inputs["prefix_latents"], inputs["prefix_valid"] = encoded
        return inputs

    prepare = WanBase.prepare

    def prepare_with_prefix(self, **kw):
        state = prepare(self, **kw)
        latents = kw.get("prefix_latents")
        state.extras["n_prefix"] = 0
        if latents is None or latents.shape[2] == 0:
            return state
        dit = self.dit
        B = state.hidden_states.shape[0]
        if latents.shape[0] != B:  # CFG duplicates the batch
            latents = torch.cat([latents] * (B // latents.shape[0]), dim=0)
            valid = torch.cat([kw["prefix_valid"]] * (B // kw["prefix_valid"].shape[0]), dim=0)
        else:
            valid = kw["prefix_valid"]
        tokens = dit.patchify(latents.to(state.hidden_states.dtype))  # (B, C, P, h, w)
        P, h, w = tokens.shape[2:]
        tokens = tokens.flatten(2).transpose(1, 2)  # (B, P*h*w, C)
        n = tokens.shape[1]
        if state.time_mod.dim() != 4:
            raise RuntimeError("prefix images need per-token time modulation (B, L, 6, dim)")
        zero = torch.zeros(B, device=tokens.device, dtype=torch.float32)
        t_embed = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, zero).to(tokens.dtype))
        t_mod = dit.time_projection(t_embed).unflatten(1, (6, dit.dim))  # (B, 6, dim)
        state.hidden_states = torch.cat([state.hidden_states, tokens], dim=1)
        state.time_mod = torch.cat(
            [state.time_mod, t_mod[:, None].expand(B, n, 6, dit.dim).to(state.time_mod.dtype)],
            dim=1,
        )
        state.rope_freqs = torch.cat(
            [state.rope_freqs, prefix_rope(dit, P, h, w, state.rope_freqs.device)], dim=0
        )
        state.extras["n_prefix"] = n
        state.extras["prefix_valid_tokens"] = expand_valid(valid, h * w)
        return state

    finalize = WanBase.finalize

    def finalize_without_prefix(self, state):
        n = state.extras.get("n_prefix", 0)
        if n:
            # A copy, not in place: gradient checkpointing re-runs the blocks in backward
            # with this same state object, which must still carry the prefix's time_mod
            # and RoPE rows.
            state = dataclasses.replace(
                state,
                hidden_states=state.hidden_states[:, :-n],
                rope_freqs=state.rope_freqs[:-n],
                time_mod=state.time_mod[:, :-n],
                extras={**state.extras, "n_prefix": 0},
            )
        return finalize(self, state)

    run_joint_loop = DualSystemMoTDriver.run_joint_loop
    build_mask = DualSystemMoTDriver._build_attention_mask

    def run_joint_loop_with_prefix(self, vstate, astate, **kw):
        self._xsteer_prefix_valid = (
            vstate.extras.get("prefix_valid_tokens") if vstate.extras.get("n_prefix") else None
        )
        try:
            return run_joint_loop(self, vstate, astate, **kw)
        finally:
            self._xsteer_prefix_valid = None

    def build_mask_with_prefix(self, s_video, s_action, video_tokens_per_frame, *, device):
        base = build_mask(self, s_video, s_action, video_tokens_per_frame, device=device)
        valid = getattr(self, "_xsteer_prefix_valid", None)
        if valid is None:
            return base
        return prefix_mask(base, s_video, valid.to(device))

    BaseWAMArchitecture.prepare_inputs = prepare_inputs_with_prefix
    WanBase.prepare = prepare_with_prefix
    WanBase.finalize = finalize_without_prefix
    DualSystemMoTDriver.run_joint_loop = run_joint_loop_with_prefix
    DualSystemMoTDriver._build_attention_mask = build_mask_with_prefix
    WanBase._xsteer_prefix = True
