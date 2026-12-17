"""OpenWAM executor (planexec S1 backend `openwam`): one fresh action chunk per call, as
upstream's deploy (openwam/deploy/engine.py + policy.py), plus the steering prefix images.

Per act(): the current observation in the L layout is the clean first frame, the state is the
proprio token, the S2 text (wrapped like training) is the prompt, and the prefix images come
from the observation's steer payload (canvas image_jpeg / element_jpegs / goal image) under the
same keys training used. The model denoises 9 video frames and 32 actions from noise
(sync schedule, upstream deploy defaults: 10 steps, no CFG); the 32 actions are returned as
one chunk of bench actions of the platform's type (robotwin: absolute end-effector `ee`;
libero: `delta_ee`). Nothing is carried between calls.

The platform is the one recorded in the checkpoint's normalization_stats.npy (copied there by
the trainer from prepare.py's file; absent = robotwin); platforms.py says how its cameras,
state and actions map to the model. Normalization and the 80-d layout use common.py (the
training dataset's code); upstream's deploy normalizer is not attached. The first act()
checks that the observation has the cameras and state keys that platform reads.

Config (deploy.yml / --set): checkpoint (training output dir with config.yaml and
checkpoint_step_*.safetensors), ckpt_name (file name incl. .safetensors; default: latest),
normalization_stats (default: the checkpoint's normalization_stats.npy), openwam_root, device,
prefix_keys (default [canvas], as trained), denoise_steps (10), execute_steps (32), seed (42),
text_encoder_device (cuda: as upstream; cpu: the umT5 text encoder, 10.6 GiB of the 24 GiB
model, stays on the CPU and its outputs are cached per prompt, for 24 GB cards; see
_CpuTextEncoder).
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .common import (
    HEIGHT,
    NUM_FRAMES,
    VIDEO_STRIDE,
    WIDTH,
    Normalizers,
    layout_frame,
    prefix_image,
    unify_index,
    wrap_prompt,
)
from .platforms import check_observation

DEFAULT_ROOT = Path(__file__).resolve().parents[5] / "third_party" / "OpenWAM"


def _decode(data) -> Image.Image:
    return Image.open(io.BytesIO(bytes(data))).convert("RGB")


class _CpuTextEncoder:
    """The umT5 text encoder kept on the CPU, standing in for video_backbone.text_encoder.

    Not an nn.Module, so moving the backbone to the GPU (set_dtype_device: backbone.to())
    leaves the encoder's weights on the CPU. Called like the encoder (token ids, mask); runs it
    on the CPU and returns its output on the model device. Outputs are cached by exact input
    (ids + mask bytes; at most `max_entries`, oldest evicted): S2 repeats a subtask while it is
    in progress, so most calls are hits. A miss costs one CPU encode (seconds).
    """

    def __init__(self, encoder, device, max_entries: int = 64):
        import collections

        self.encoder = encoder.eval()
        self.device = device
        self.max_entries = max_entries
        self.cache = collections.OrderedDict()

    def __call__(self, ids, mask):
        import torch

        key = (ids.cpu().numpy().tobytes(), mask.cpu().numpy().tobytes())
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key].clone()
        with torch.no_grad():
            out = self.encoder(ids.cpu(), mask.cpu()).to(self.device)
        self.cache[key] = out
        while len(self.cache) > self.max_entries:
            self.cache.popitem(last=False)
        return out.clone()

    def eval(self):
        return self

    def to(self, *args, **kwargs):  # the backbone moves; the encoder stays on the CPU
        return self


class OpenWAMExecutor:
    action_type = "ee"  # set per instance from the checkpoint's platform
    observe_every_step = False

    def __init__(self, config: dict[str, Any]):
        if not config.get("checkpoint"):
            raise ValueError("openwam executor needs `checkpoint` (a training output dir)")
        root = Path(config.get("openwam_root") or os.environ.get("OPENWAM_ROOT", DEFAULT_ROOT))
        sys.path.insert(0, str(root))
        import torch
        from openwam.deploy import model_loader

        from .model_patch import encode_prefix, install

        install()
        self.torch, self.encode_prefix = torch, encode_prefix
        ckpt = str(config["checkpoint"])
        build_normalizer = model_loader._build_normalizer
        model_loader._build_normalizer = lambda cfg, ckpt_dir: None  # common.MinMax instead
        device = config.get("device", "cuda:0")
        text_on_cpu = str(config.get("text_encoder_device", "cuda")) == "cpu"
        try:
            # text encoder on the CPU: load everything there, swap the encoder for its CPU
            # stand-in, then move the rest to the GPU (loading on the GPU first would need
            # the whole 24 GiB there)
            self.cfg, self.model = model_loader.load_from_checkpoint_dir(
                ckpt, device="cpu" if text_on_cpu else device, ckpt_name=config.get("ckpt_name")
            )
        finally:
            model_loader._build_normalizer = build_normalizer
        if text_on_cpu:
            vb = self.model.video_backbone
            encoder = vb._modules.pop("text_encoder")
            vb.__dict__["text_encoder"] = _CpuTextEncoder(encoder, torch.device(device))
            self.model.set_dtype_device(self.model.dtype, torch.device(device))
            self.model.eval()
            torch.cuda.empty_cache()
        self.model.normalizer = None
        stats = config.get("normalization_stats") or Path(ckpt) / "normalization_stats.npy"
        norms = Normalizers(stats)
        self.platform = norms.platform
        self.action_type = self.platform.action_type
        self.normalizer, self.state_normalizer = norms.action, norms.state
        self.checked = False
        self.dst_index = unify_index(self.platform)
        self.state_index = unify_index(self.platform, state=True)
        self.active = torch.zeros(self.model.action_dim, dtype=torch.bool)
        self.active[torch.as_tensor(self.dst_index, dtype=torch.long)] = True  # raw dim i -> dst[i]
        self.prefix_keys = list(config.get("prefix_keys", ["canvas"]))
        self.denoise_steps = int(config.get("denoise_steps", 10))
        self.execute_steps = int(config.get("execute_steps", NUM_FRAMES - 1))
        self.seed = int(config.get("seed", 42))

    def reset(self, seed: int | None = None) -> None:
        pass  # stateless between calls, like upstream's deploy

    # ------------------------------------------------------------------- inputs

    def _prefix_images(self, inp) -> list:
        images = []
        for key in self.prefix_keys:
            if key == "goal":
                data = inp.goal_image
            elif key == "canvas":
                data = inp.canvas_jpeg
            else:
                data = inp.canvas_elements.get(key)
            images.append(prefix_image(_decode(data)) if data is not None else None)
        return images

    def _proprio(self, state):
        from openwam.dataloader.utils.unify_action import UNIFY_DIM, map_to_unify

        unified, _ = map_to_unify(
            self.state_normalizer.normalize(self.platform.live_state(state)),
            self.state_index,
            UNIFY_DIM,
        )
        return self.torch.from_numpy(unified.astype(np.float32))  # (1, 80)

    # --------------------------------------------------------------------- act

    def act(self, inp) -> list[dict[str, Any]]:
        from openwam.dataloader.utils.unify_action import unmap_from_unify
        from openwam.deploy.denoise_schedule import make_schedule

        torch, model, spec = self.torch, self.model, self.platform
        if not self.checked:
            check_observation(spec, inp.images, inp.state)
            self.checked = True
        frame = layout_frame(
            {slot: Image.fromarray(inp.images[std]) for slot, std in spec.cameras.items()},
            spec.layout,
        )
        extra = {}
        encoded = self.encode_prefix(
            model.video_backbone,
            [{"prefix_images": self._prefix_images(inp)}],
            model.dtype,
            model.device,
        )
        if encoded is not None:
            extra = {"prefix_latents": encoded[0], "prefix_valid": encoded[1]}
        shift = getattr(model.action_backbone, "shift_action", None) or 5.0
        schedule = make_schedule(
            "sync",
            video_scheduler=model.video_scheduler,
            action_scheduler=model.action_scheduler,
            num_steps=self.denoise_steps,
            shift=shift,
            shift_video=getattr(model.video_backbone, "shift_video", None),
            lead="video",
            alpha=1.0,
            offset=0.0,
        )
        with torch.no_grad():
            result = model.generate(
                schedule,
                wrap_prompt(inp.text or ""),
                first_frame_image=[frame],
                num_frames=len(range(0, NUM_FRAMES, VIDEO_STRIDE)),
                action_num_frames=NUM_FRAMES,
                height=HEIGHT,
                width=WIDTH,
                seed=self.seed,
                num_inference_steps=self.denoise_steps,
                shift=shift,
                decode_video=False,
                proprio=self._proprio(inp.state),
                active_action_mask=self.active,
                **extra,
            )
        actions = self.normalizer.denormalize(
            unmap_from_unify(np.asarray(result["actions"]), self.dst_index)
        )
        rows = actions[: self.execute_steps]
        if spec.to_bench_chunk is not None:
            return spec.to_bench_chunk(rows, inp.state)
        return [spec.to_bench(row) for row in rows]
