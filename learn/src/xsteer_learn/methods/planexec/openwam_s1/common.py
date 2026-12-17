"""What training (data.py) and inference (infer.py) must do identically for the OpenWAM S1,
on every platform; the per-platform part (cameras, vectors, actions) is in platforms.py.

Upstream OpenWAM conventions (openwam/dataloader/*, configs/dataloader/*) unless noted:
- frames: 3-slot L layout at 384x320 (top 256x320, two bottom slots 128x160 each; a slot the
  platform has no camera for is black). Ours, robocasa365 only: a 4-slot layout, the same
  top slot and three bottom slots of 128x107/107/106 (layout4_frame);
- actions / proprio: the platform's raw vector, min-max to [-1, 1] with its rot6d dims pinned
  to [-1, 1], scattered into the 80-d unified layout;
- prompt: "A video recorded from a robot's point of view executing the following
  instruction: <text>".
Differences from upstream, on purpose:
- RoboTwin quaternions are read as wxyz. RoboTwin's endpose and our data are w-first;
  upstream's reader treats them as xyzw, which only round-trips inside its own RoboTwin
  fine-tunes. We start from the alpha foundation model, pretrained on correctly converted data.
- prefix images (the S2 canvas etc.) are resized to the head slot (256x320), the same
  BILINEAR resize the L layout applies to the head camera, and encoded as one latent frame.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .platforms import (  # noqa: F401  (RoboTwin helpers, kept importable from here)
    LAYOUT,
    LAYOUT4,
    ROBOTWIN,
    PlatformSpec,
    eef20,
    eef20_to_bench,
)
from .platforms import get as get_platform

HEIGHT, WIDTH = 384, 320
HEAD_HW = (256, 320)  # the head camera's slot of the L layout
NUM_FRAMES = 33  # raw rows per window: proprio + 32 actions
VIDEO_STRIDE = 4  # 9 video frames, 3 latent frames
PROMPT_PREFIX = (
    "A video recorded from a robot's point of view executing the following instruction: "
)


def wrap_prompt(text: str) -> str:
    return PROMPT_PREFIX + text


def layout_frame(frames: dict, layout: tuple = LAYOUT) -> Image.Image:
    """{layout camera: PIL} -> the 384x320 model frame: upstream's L layout, or layout4_frame
    for a 4-slot layout (a platform's spec.layout)."""
    if len(layout) == 4:
        return layout4_frame(frames, layout)
    from openwam.dataloader.transforms.multiview import assemble_multiview_layout

    return assemble_multiview_layout(frames, list(layout), HEIGHT, WIDTH)


def layout4_frame(frames: dict, layout: tuple = LAYOUT4) -> Image.Image:
    """Head on top (256x320, as in the L layout), three cameras side by side below (128 high,
    widths 107/107/106); each BILINEAR-stretched to its slot like upstream, missing = black."""
    top_h = HEAD_HW[0]
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
    head = frames.get(layout[0])
    if head is not None:
        canvas.paste(head.convert("RGB").resize((WIDTH, top_h), Image.BILINEAR), (0, 0))
    edges = [round(WIDTH * k / 3) for k in range(4)]  # 0, 107, 213, 320
    for k, slot in enumerate(layout[1:]):
        frame = frames.get(slot)
        if frame is not None:
            w = edges[k + 1] - edges[k]
            canvas.paste(
                frame.convert("RGB").resize((w, HEIGHT - top_h), Image.BILINEAR), (edges[k], top_h)
            )
    return canvas


def prefix_image(image: Image.Image) -> Image.Image:
    """A steering image at the head slot size, resized like the head camera."""
    return image.convert("RGB").resize((HEAD_HW[1], HEAD_HW[0]), Image.BILINEAR)


# ------------------------------------------------------------------- normalization


class MinMax:
    """Upstream min-max: x -> 2 (x - min) / (max - min) - 1, rot6d dims pinned to [-1, 1]."""

    def __init__(self, stats: dict, rot6d_dims=ROBOTWIN.rot6d_dims):
        self.min = np.asarray(stats["min"], dtype=np.float64)
        self.max = np.asarray(stats["max"], dtype=np.float64)
        self.min[list(rot6d_dims)] = -1.0
        self.max[list(rot6d_dims)] = 1.0
        self.range = np.maximum(self.max - self.min, 1e-8)

    def normalize(self, x):
        return (2.0 * (np.asarray(x, dtype=np.float64) - self.min) / self.range - 1.0).astype(
            np.float32
        )

    def denormalize(self, y):
        return ((np.asarray(y, dtype=np.float64) + 1.0) / 2.0 * self.range + self.min).astype(
            np.float32
        )


def load_stats(path) -> dict:
    """The action stats block ("eef") of a normalization_stats.npy (or a bare {min, max})."""
    stats = np.load(path, allow_pickle=True).item()
    return stats["eef"] if "eef" in stats else stats


class Normalizers:
    """Action and proprio normalizers of a normalization_stats.npy and the platform it names.

    {"platform": name, "eef": action stats, "eef_state": proprio stats}; "eef_state" is
    absent where proprio and actions are the same vector (robotwin), "platform" is absent in
    files made before platforms existed (robotwin).
    """

    def __init__(self, path):
        stats = np.load(path, allow_pickle=True).item()
        self.platform: PlatformSpec = get_platform(stats.get("platform"))
        action = stats["eef"] if "eef" in stats else stats
        dims = self.platform.rot6d_dims
        state_dims = self.platform.state_rot6d_dims or dims
        self.action = MinMax(action, dims)
        self.state = MinMax(stats["eef_state"], state_dims) if "eef_state" in stats else self.action


def save_stats(path, spec: PlatformSpec, action: tuple, state: tuple | None = None) -> None:
    """Write normalization_stats.npy: per-dim (min, max) of actions and, if different, proprio."""
    out = {
        "platform": spec.name,
        "eef": {"min": list(map(float, action[0])), "max": list(map(float, action[1]))},
    }
    if state is not None:
        out["eef_state"] = {"min": list(map(float, state[0])), "max": list(map(float, state[1]))}
    np.save(path, out)


def unify_index(spec: PlatformSpec = ROBOTWIN, state: bool = False) -> np.ndarray:
    """Slots of the 80-d unified vector of the platform's action (or, state=True, proprio)
    dims."""
    from openwam.dataloader.utils.unify_action import UNIFY_DIM, parse_unify_spec

    spec_map = spec.state_unify_map if state and spec.state_unify_map else spec.unify_map
    return parse_unify_spec(list(spec_map), UNIFY_DIM)
