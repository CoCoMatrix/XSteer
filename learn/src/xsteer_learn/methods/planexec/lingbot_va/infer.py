"""LingBot-VA executor (planexec S1 backend `lingbot_va`): closed-loop inference with the
steering images of the current subtask in the KV cache, matching training (model_patch.py).

Upstream's RoboTwin server and client (wan_va/wan_va_server.py, evaluation/robotwin/
eval_polict_client_openpi.py) run one episode as one autoregressive rollout. Training here
cuts episodes into g1 subtasks, so inference runs one rollout per subtask:

- a new subtask (S2 text, canvas or goal image changed) resets the transformer's KV cache
  and the streaming VAE, encodes the new text, and puts the prefix images into the cache
  first: one forward pass at timestep 0 whose tokens see only each other (bidirectional),
  as in training. Their cache slots are pinned, so the attention window never evicts them;
- actions are 16-d end-effector poses relative to the pose at the start of the subtask
  (training: relative to the sample's first row), sent to the platform as absolute `ee`;
- each chunk is `frame_chunk_size` latent frames x 16 actions (the first chunk of a
  subtask skips latent frame 0, the observation itself). Every 4th observation inside the
  chunk is a key frame; after the chunk, key frames and the predicted actions go into the
  KV cache (upstream `compute_kv_cache`), and the next chunk is generated.

Everything else (schedulers, CFG, streaming VAE, action normalization) is upstream's
VA_Server code, called as is.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_LINGBOT_ROOT = Path(__file__).resolve().parents[5] / "third_party" / "lingbot-va"
CAMS = {  # LingBot-VA observation key -> bench standard camera
    "observation.images.cam_high": "head",
    "observation.images.cam_left_wrist": "left_wrist",
    "observation.images.cam_right_wrist": "right_wrist",
}
ARMS = ("left", "right")
PREFIX_KEYS = ("overlay", "box", "trace", "point", "contact", "goal")
KEY_FRAME_EVERY = 4  # actions per video frame (16 actions per latent frame / VAE stride 4)


def import_server(lingbot_root):
    """Import upstream wan_va/wan_va_server.py the way it imports itself."""
    sys.path.insert(0, str(Path(lingbot_root) / "wan_va"))
    if not (
        importlib.util.find_spec("flash_attn_interface") or importlib.util.find_spec("flash_attn")
    ):  # model.py imports flash-attn at module level; inference uses torch attention
        fa = types.ModuleType("flash_attn_interface")
        fa.flash_attn_func = None
        sys.modules["flash_attn_interface"] = fa
    import modules.model as model_module
    import wan_va_server as server

    install_pinned_cache(model_module)
    return server


def install_pinned_cache(model_module):
    """KV cache slots marked `pinned` are never evicted by the attention window."""
    attention = model_module.WanAttention
    if getattr(attention, "_xsteer_pinned", False):
        return
    init_kv_cache = attention.init_kv_cache

    def init_with_pins(self, cache_name, *args, **kwargs):
        init_kv_cache(self, cache_name, *args, **kwargs)
        if self.attn_caches is not None:
            cache = self.attn_caches[cache_name]
            cache["pinned"] = cache["mask"].clone()  # all False

    def allocate_slots(self, cache_name, key_size):
        cache = self.attn_caches[cache_name]
        mask, ids, pinned = cache["mask"], cache["id"], cache["pinned"]
        free = (~mask).nonzero(as_tuple=False).squeeze(-1)
        if free.numel() < key_size:  # evict the oldest unpinned entries (upstream order)
            used = (mask & ~pinned).nonzero(as_tuple=False).squeeze(-1)
            order = ids[used].argsort()
            to_free = used[order[: key_size - free.numel()]]
            mask[to_free] = False
            ids[to_free] = -1
            free = (~mask).nonzero(as_tuple=False).squeeze(-1)
        assert free.numel() >= key_size
        return free[:key_size]

    attention.init_kv_cache = init_with_pins
    attention.allocate_slots = allocate_slots
    attention._xsteer_pinned = True


def add_init_pose(rel, init):
    """Upstream client's add_init_pose (inverse of dataset.get_relative_pose), one row of 16:
    translation added, rotation composed after the initial one; quaternions renormalized."""
    from scipy.spatial.transform import Rotation as R

    out = []
    for arm in range(2):
        new, base = rel[arm * 8 : arm * 8 + 8], init[arm * 8 : arm * 8 + 8]
        rot = (R.from_quat(base[3:7][None]) * R.from_quat(new[3:7][None])).as_quat().reshape(-1)
        out.append(np.concatenate([new[:3] + base[:3], rot / np.linalg.norm(rot), new[7:8]]))
    return np.concatenate(out)


class LingbotVAExecutor:
    """planexec S1 executor. Config keys (deploy.yml / --set):

    checkpoint         transformer dir of a post-trained checkpoint
                       (<save-root>/checkpoints/checkpoint_step_<N>/transformer)
    lingbot_model      lingbot-va-base dir (vae/, text_encoder/, tokenizer/)
    lingbot_root       upstream checkout (default: learn/third_party/lingbot-va)
    prefix_keys        prefix images in training order: `overlay` = the S2 canvas with
                       every mark, `box` / `trace` / `point` / `contact` = one mark alone,
                       `goal` = the goal image (default [overlay], as trained)
    device             e.g. cuda:0
    frame_chunk_size, guidance_scale, action_guidance_scale, num_inference_steps,
    action_num_inference_steps   upstream RoboTwin defaults unless set
    record_dir         if set, upstream's per-chunk latents / actions are saved under it
    """

    action_type = "ee"
    observe_every_step = True

    def __init__(self, config: dict[str, Any]):
        import torch

        for key in ("checkpoint", "lingbot_model"):
            if not config.get(key):
                raise ValueError(f"lingbot_va executor needs `{key}`")
        server = import_server(config.get("lingbot_root") or DEFAULT_LINGBOT_ROOT)
        from easydict import EasyDict

        from configs import VA_CONFIGS

        from .model_patch import prefix_grid_id

        self.prefix_grid_id = prefix_grid_id
        self.prefix_keys = list(config.get("prefix_keys", ["overlay"]))
        unknown = set(self.prefix_keys) - set(PREFIX_KEYS)
        if unknown:
            raise ValueError(f"prefix_keys {sorted(unknown)}; S2 provides {list(PREFIX_KEYS)}")

        cfg = EasyDict(dict(VA_CONFIGS["robotwin"]))
        cfg.wan22_pretrained_model_name_or_path = config["lingbot_model"]
        cfg.enable_offload = False
        cfg.save_root = config.get("record_dir") or tempfile.mkdtemp(prefix="lingbot_va_")
        for key in (
            "frame_chunk_size",
            "guidance_scale",
            "action_guidance_scale",
            "num_inference_steps",
            "action_num_inference_steps",
        ):
            if key in config:
                cfg[key] = type(cfg[key])(config[key])
        device = torch.device(config.get("device", "cuda:0"))
        torch.cuda.set_device(device)
        cfg.local_rank = device.index or 0
        if not config.get("record_dir"):
            server.save_async = lambda *args, **kwargs: None
        server.tqdm = lambda x: x

        # VA_Server loads <model>/transformer; take the transformer from the checkpoint.
        load_transformer = server.load_transformer
        server.load_transformer = lambda path, **kw: load_transformer(config["checkpoint"], **kw)
        try:
            self.va = server.VA_Server(cfg)
        finally:
            server.load_transformer = load_transformer
        self.cfg, self.torch = cfg, torch
        self._wrap_cache_size()
        self.subtask = None

    # ------------------------------------------------------------------ cache plumbing

    def _wrap_cache_size(self):
        """Grow every new KV cache by the prefix tokens of the current subtask."""
        transformer = self.va.transformer
        self.extra_tokens = 0

        def create_empty_cache(cache_name, attn_window, latent_tokens, action_tokens, **kw):
            # upstream size (attn_window / 2 chunks) plus the pinned prefix
            total = (attn_window // 2) * (latent_tokens + action_tokens) + self.extra_tokens
            for block in transformer.blocks:
                block.attn1.init_kv_cache(
                    cache_name,
                    total,
                    transformer.num_attention_heads,
                    transformer.attention_head_dim,
                    kw["device"],
                    kw["dtype"],
                    kw["batch_size"],
                )

        transformer.create_empty_cache = create_empty_cache

    def _encode_image(self, image):
        """One RGB image -> one clean latent frame [1, C, 1, h, w] at the head camera size,
        as convert.Encoder.video (non-streaming VAE, mean of the posterior, normalized)."""
        torch, F = self.torch, self.torch.nn.functional
        vae = self.va.vae
        x = torch.from_numpy(np.ascontiguousarray(image)).float().permute(2, 0, 1)[:, None]
        x = F.interpolate(
            x, size=(self.cfg.height, self.cfg.width), mode="bilinear", align_corners=False
        )
        x = (x / 255.0 * 2.0 - 1.0)[None].to(self.va.device, self.va.dtype)
        mu = vae.encode(x).latent_dist.mean.float()
        mean = torch.tensor(vae.config.latents_mean, device=mu.device).view(1, -1, 1, 1, 1)
        inv_std = 1.0 / torch.tensor(vae.config.latents_std, device=mu.device).view(1, -1, 1, 1, 1)
        return ((mu - mean) * inv_std).to(self.va.dtype)

    @staticmethod
    def _decode(data):
        from PIL import Image

        return np.asarray(Image.open(io.BytesIO(bytes(data))).convert("RGB"))

    def _prefix_images(self, inp):
        images = []
        for key in self.prefix_keys:
            if key == "overlay" and inp.canvas_jpeg is not None:
                images.append(self._decode(inp.canvas_jpeg))
            elif key == "goal" and inp.goal_image is not None:
                images.append(self._decode(inp.goal_image))
            elif key in inp.canvas_elements:
                images.append(self._decode(inp.canvas_elements[key]))
        return images  # missing images are dropped, as training's --prefix-missing drop

    def _put_prefix(self, images):
        """Prefix forward pass at timestep 0 into the (empty) cache, then pin its slots."""
        torch, va = self.torch, self.va
        latents = torch.cat([self._encode_image(img) for img in images], dim=2)  # 1 C P h w
        P, h, w = latents.shape[2:]
        h_offset = (va.latent_height - h) // self.cfg.patch_size[1]  # head rows of the T shape
        grid = self.prefix_grid_id(P, h, w, h_offset, self.cfg.patch_size).to(va.device)
        inputs = {
            "noisy_latents": latents,
            "timesteps": torch.zeros(P, dtype=torch.float32, device=va.device),
            "grid_id": grid,
            "text_emb": va.prompt_embeds.to(va.dtype).clone(),
        }
        with torch.no_grad():  # _repeat_input_for_cfg doubles the batch for CFG itself
            va.transformer(
                va._repeat_input_for_cfg(inputs),
                update_cache=2,
                cache_name=va.cache_name,
                action_mode=False,
            )
        for block in va.transformer.blocks:
            cache = block.attn1.attn_caches[va.cache_name]
            cache["pinned"] |= cache["mask"]

    # ------------------------------------------------------------------- executor API

    def reset(self, seed: int | None = None) -> None:
        self.subtask = None
        self.pending = None
        if seed is not None:
            self.torch.manual_seed(seed)

    @staticmethod
    def _frame(inp):
        return {key: inp.images[cam] for key, cam in CAMS.items()}

    @staticmethod
    def _pose(inp):
        return np.concatenate(
            [np.r_[inp.state[f"{arm}_ee_pose"], inp.state[f"{arm}_gripper"]] for arm in ARMS]
        )

    def _start_subtask(self, inp, key):
        images = self._prefix_images(inp)
        tokens_per_image = (self.cfg.height // 16 // self.cfg.patch_size[1]) * (
            self.cfg.width // 16 // self.cfg.patch_size[2]
        )
        self.extra_tokens = len(images) * tokens_per_image
        self.va._reset(prompt=inp.text or "")
        if images:
            self._put_prefix(images)
        self.subtask = key
        self.init_pose = self._pose(inp)
        self.pending = None

    def observe(self, inp) -> None:
        if self.pending is None:
            return
        self.pending["steps"] += 1
        if self.pending["steps"] % KEY_FRAME_EVERY == 0:
            self.pending["frames"].append(self._frame(inp))

    def _feed_back(self, inp) -> bool:
        """Key frames and predicted actions of the finished chunk into the KV cache."""
        self.observe(inp)  # the observation after the chunk's last action
        pending, self.pending = self.pending, None
        if len(pending["frames"]) * KEY_FRAME_EVERY != pending["executed"]:
            return False  # the chunk was cut short
        self.va._compute_kv_cache({"obs": pending["frames"], "state": pending["actions"]})
        return True

    def act(self, inp) -> list[dict[str, Any]]:
        canvas = hashlib.sha1(inp.canvas_jpeg).hexdigest() if inp.canvas_jpeg else None
        goal = inp.goal_image if "goal" in self.prefix_keys else None
        goal = hashlib.sha1(goal).hexdigest() if goal else None
        key = (inp.text, canvas, goal)
        if key != self.subtask or (self.pending is not None and not self._feed_back(inp)):
            self._start_subtask(inp, key)
        first = self.va.frame_st_id == 0
        actions, _ = self.va._infer({"obs": [self._frame(inp)]}, frame_st_id=self.va.frame_st_id)
        # actions: [16, frames, 16]; latent frame 0 of a subtask is the observation itself
        rows = actions[:, 1:] if first else actions
        rows = rows.reshape(actions.shape[0], -1).T
        chunk = []
        for row in rows:
            pose = add_init_pose(row.astype(np.float64), self.init_pose)
            chunk.append(
                {
                    f"{arm}_{name}": value
                    for i, arm in enumerate(ARMS)
                    for name, value in (
                        ("ee_pose", pose[i * 8 : i * 8 + 7]),
                        ("gripper", np.clip(pose[i * 8 + 7 : i * 8 + 8], 0.0, 1.0)),
                    )
                }
            )
        self.pending = dict(actions=actions, executed=len(chunk), steps=0, frames=[])
        return chunk
