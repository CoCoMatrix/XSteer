"""Shared ICL inference worker. All action denormalization stays in the shipped core."""
import hashlib
import importlib.util
import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import random
import sys
import types

import numpy as np
import torch

from .actions import executable
from .attention import install
from .plan import check, check_text, sha
from .video import demo_frames

# The non-ICL module imports FlashAttention eagerly. This process uses masked SDPA.
if all(importlib.util.find_spec(name) is None for name in ("flash_attn_interface", "flash_attn")):
    def unavailable(*args, **kwargs):
        raise RuntimeError("Unexpected FlashAttention call on the masked SDPA path")

    shim = types.ModuleType("flash_attn_interface")
    shim.flash_attn_func = unavailable
    sys.modules[shim.__name__] = shim

from wan_va.configs import VA_CONFIGS
from wan_va.modules import icl_model
from wan_va.modules.icl_model import OBSERVATION_CACHE_TYPE
from wan_va.modules.utils import (WanVAEStreamingWrapper, load_text_encoder, load_tokenizer,
                                  load_transformer, load_vae)
from wan_va.utils import FlowMatchScheduler
from wan_va.wan_va_server import VA_Server


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def configure(spec, stats):
    cfg = deepcopy(VA_CONFIGS["robotwin"])
    cfg.height, cfg.width = spec.SIZE
    cfg.attn_window = spec.WINDOW
    cfg.action_per_frame = spec.ACTIONS_PER_FRAME
    cfg.frame_chunk_size = spec.CHUNK
    cfg.obs_cam_keys = list(spec.CAMERAS.values())
    cfg.used_action_channel_ids = list(spec.SLOTS)
    cfg.inverse_used_action_channel_ids = [len(spec.SLOTS)] * cfg.action_dim
    for index, channel in enumerate(spec.SLOTS):
        cfg.inverse_used_action_channel_ids[channel] = index
    cfg.norm_stat = spec.statistics(stats)
    if spec.PLATFORM != "robotwin":
        cfg.icl_height = cfg.icl_width = 128
    return cfg


class Sampler(VA_Server):
    def __init__(self, spec, assets):
        install(icl_model)
        self.spec = spec
        base = Path(assets["base"])
        cfg = configure(spec, json.loads(Path(assets["stats"]).read_bytes()))
        self.job_config = cfg
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = torch.bfloat16
        self.env_type, self.cache_name, self.use_icl_model = cfg.env_type, "pos", True
        self.empty_text_emb = torch.load(assets["empty"], map_location="cpu", weights_only=True)
        self.empty_text_emb = self.empty_text_emb.reshape(1, 512, 4096).to(self.device, self.dtype)
        self.tokenizer = load_tokenizer(str(base / "tokenizer"))
        self.text_encoder = load_text_encoder(str(base / "text_encoder"), self.dtype, self.device).eval()
        self.vae = load_vae(str(base / "vae"), self.dtype, self.device).eval()
        self.streaming_vae = WanVAEStreamingWrapper(self.vae)
        self.streaming_vae_half = None
        self.transformer = load_transformer(assets["transformer"], self.dtype, self.device,
                                            icl_model=True, local_files_only=True).eval()
        self.transformer.attn_window = cfg.attn_window
        self.scheduler = FlowMatchScheduler(shift=cfg.snr_shift, sigma_min=0., extra_one_step=True)
        self.action_scheduler = FlowMatchScheduler(shift=cfg.action_snr_shift, sigma_min=0., extra_one_step=True)

    @lru_cache(maxsize=8)
    def text(self, instruction):
        value = self._get_t5_prompt_embeds(instruction)
        check(value.shape == (1, 512, 4096) and torch.isfinite(value).all().item()
              and not torch.equal(value, self.empty_text_emb), "Invalid instruction embedding")
        return value.cpu()

    def encode_prompt(self, *, prompt, **kwargs):
        return self.text(check_text(prompt)).to(self.device, self.dtype), self.empty_text_emb

    @lru_cache(maxsize=4)
    def demo(self, path, expected):
        check(sha(path) == expected, "Changed video")
        frames = demo_frames(path, self.spec.PLATFORM)
        pixels = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].to(self.device, self.dtype)
        mu = self.vae.encode(pixels / 127.5 - 1).latent_dist.mode()
        mean = mu.new_tensor(self.vae.config.latents_mean, dtype=torch.float32)
        std = mu.new_tensor(self.vae.config.latents_std, dtype=torch.float32)
        z = self.normalize_latents(mu, mean, std.reciprocal())
        n, h, w, _ = frames.shape
        check(z.shape == (1, 48, 1 + (n - 1) // 4, h // 16, w // 16)
              and torch.isfinite(z).all().item(), "Invalid demonstration latent")
        return z.cpu()

    def _load_or_encode_icl(self, video_path, latent_path):
        self.demo_text = self.prompt_embeds
        self.demo_z = self.demo(video_path, self.expected)
        return self.demo_z.to(self.device, self.dtype), self.demo_text

    def prefix(self, image):
        first = self._encode_initial_obs({"obs": image})
        check(first.shape == (1, 48, 1, self.latent_height, self.latent_width), "Invalid first observation")
        zeros = first.new_zeros((1, 30, 1, self.action_per_frame, 1))
        for field, value, mode in (("video", first, "latent"), ("action", zeros, "action")):
            inputs = self._prepare_icl_stream(value, 0, field, OBSERVATION_CACHE_TYPE)
            self.transformer(inputs, update_cache=1, cache_name=self.cache_name,
                             mode=f"forward_{mode}_only", clean_window_cache=field == "action")
        self.chunk_idx = 1

    @torch.inference_mode()
    def predict(self, images, start=None):
        spec = self.spec
        receipt = None
        check(all(list(frame) == self.job_config.obs_cam_keys for frame in images), "Camera order changed")
        if start is not None:
            check(len(images) == 1, "Expected one initial observation")
            seed, instruction, path, self.expected = start
            random.seed(seed)
            np.random.seed(seed % (2 ** 32))
            torch.manual_seed(seed)
            self._reset_icl(check_text(instruction), True, path, "", 1., 5.)
            check(torch.equal(self.demo_text, self.target_prompt_embeds), "Prompt branches disagree")
            receipt = dict(instruction=instruction, text_sha256=tensor_sha(self.demo_text),
                           latent_sha256=tensor_sha(self.demo_z), video_sha256=self.expected,
                           attn_window=self.transformer.attn_window, frame_chunk_size=spec.CHUNK,
                           action_per_frame=self.action_per_frame, cameras=self.job_config.obs_cam_keys)
            if spec.CHUNK == 1:
                self.prefix(images[0])
        else:
            check(len(images) == self.previous_steps, "Incomplete observation history")
            # Wan VAE reduces time by four. RoboTwin stores one observation every four controls.
            stride = self.action_per_frame // 4
            self._compute_icl_kv_cache({"obs": images[stride - 1::stride]})
        values = self._infer_icl({"obs": images[0]} if self.chunk_idx == 0 else {})
        actions = executable(values, spec, start is not None)
        self.previous_steps = len(actions)
        return actions, receipt
