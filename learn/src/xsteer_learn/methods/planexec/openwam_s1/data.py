"""g1 subtask windows for OpenWAM training, registered as dataset type "xsteer_g1".

The platform (platforms.py) is the one prepare.py recorded in normalization_stats.npy; it
decides how raw rows, frames and actions are read. Samples follow the upstream reader of
that platform (same keys, masks and padding): RoboTwinDataset._build_sample (action t =
state of row t + 1) or LiberoDataset (action t = command of row t, proprio from its own
stats). Steering choices are the LingBot-VA adapter's:
- windows start at every row of a g1 subtask [start, end) and stop at its end: rows past the
  end are padded with the last row and masked out (upstream does this at the episode end);
- text: the subtask's L_rich instruction, or with text_source "lcoord" its marks written as
  text coordinates (bench xsteer.primitives.lcoord.lcoord_sentence_from_report, the
  function S2 uses), falling back to L_rich with text_fallback_prob or when it has no marks;
- prefix images (sample["prefix_images"], consumed by model_patch): drawn online from the
  subtask's start frame and steer.json by a canvas renderer (bench
  xsteer.primitives.canvas.load_renderer; a file path, or null for the default g1) and
  JPEG-encoded like the evaluation loop does. prefix_keys names the renderer's images
  ("canvas" = every mark; the default renderer also returns "box" / "trace" / "point" /
  "contact") or "goal" (goal.png). A key the subtask lacks is None (masked); all keys are
  dropped together with prefix_drop_prob.

Config (configs/dataloader/xsteer_g1.yaml): data_dir (prepare.py output), renderer,
prefix_keys, prefix_drop_prob, text_source, text_fallback_prob, tasks, window_stride.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import h5py
import numpy as np
import torch
from openwam.dataloader.bases import BaseDataset
from openwam.dataloader.registry import register_dataset
from openwam.dataloader.utils.unify_action import UNIFY_DIM, map_to_unify, unmap_from_unify
from PIL import Image

from .common import (
    NUM_FRAMES,
    VIDEO_STRIDE,
    Normalizers,
    layout_frame,
    prefix_image,
    unify_index,
    wrap_prompt,
)
from .platforms import decode  # noqa: F401  (kept importable from here)


def _get(config, key, default=None):
    try:
        value = config.get(key, default)
    except AttributeError:
        value = getattr(config, key, default)
    return default if value is None and default is not None else value


@register_dataset("xsteer_g1")
class G1WindowDataset(BaseDataset):
    @classmethod
    def from_config(cls, config, split: str = "train"):
        return cls(
            data_dir=_get(config, "data_dir"),
            renderer=_get(config, "renderer"),
            prefix_keys=list(_get(config, "prefix_keys", ["canvas"])),
            prefix_drop_prob=float(_get(config, "prefix_drop_prob", 0.1)),
            text_source=_get(config, "text_source", "lrich"),
            text_fallback_prob=float(_get(config, "text_fallback_prob", 0.1)),
            tasks=_get(config, "tasks"),
            window_stride=int(_get(config, "window_stride", 1)),
            split=split,
        )

    def __init__(
        self,
        data_dir,
        renderer=None,
        prefix_keys=("canvas",),
        prefix_drop_prob=0.1,
        text_source="lrich",
        text_fallback_prob=0.1,
        tasks=None,
        window_stride=1,
        split="train",
    ):
        if text_source not in ("lrich", "lcoord"):
            raise ValueError("text_source must be lrich or lcoord")
        self.root = Path(data_dir)
        rows = [json.loads(x) for x in (self.root / "index.jsonl").read_text().splitlines()]
        if tasks:
            rows = [r for r in rows if r["task"] in set(tasks)]
        self.rows = rows
        self.windows = [
            (i, s)
            for i, r in enumerate(rows)
            for s in range(r["start"], r["end"] - 1, window_stride)
        ]
        self.renderer_path = renderer
        self._renderer = None  # loaded lazily (per DataLoader worker)
        self.prefix_keys = list(prefix_keys)
        self.prefix_drop_prob = prefix_drop_prob
        self.text_source = text_source
        self.text_fallback_prob = text_fallback_prob
        self.split = split
        self.normalization_stats_path = str(self.root / "normalization_stats.npy")
        norms = Normalizers(self.normalization_stats_path)
        self.platform = norms.platform
        self.normalizer, self.state_normalizer = norms.action, norms.state
        self.dst_index = unify_index(self.platform)
        self.state_index = unify_index(self.platform, state=True)
        self.num_action_steps = NUM_FRAMES - 1
        self.video_indices = list(range(0, NUM_FRAMES, VIDEO_STRIDE))

    # ------------------------------------------------------------- dataset protocol

    def __len__(self):
        return len(self.windows)

    @property
    def action_dim(self) -> int:
        return UNIFY_DIM

    @property
    def normalization_stats(self):
        return {"min": self.normalizer.min.tolist(), "max": self.normalizer.max.tolist()}

    def denormalize_action(self, action):
        return self.normalizer.denormalize(unmap_from_unify(np.asarray(action), self.dst_index))

    # ----------------------------------------------------------------------- parts

    def renderer(self):
        if self._renderer is None:
            from xsteer.primitives.canvas import load_renderer

            self._renderer = load_renderer(self.renderer_path)
        return self._renderer

    def text(self, row, report) -> str:
        if self.text_source == "lcoord" and random.random() >= self.text_fallback_prob:
            from xsteer.primitives.lcoord import lcoord_sentence_from_report

            sentence = lcoord_sentence_from_report(
                report,
                row["stage"],
                object_label=row.get("object_label"),
                destination_label=row.get("destination_label"),
                instruction=row.get("instruction") or "",
            )
            if sentence:
                return sentence
        return row["text"]

    def prefix_images(self, row, report):
        if not self.prefix_keys or random.random() < self.prefix_drop_prob:
            return []
        from xsteer.primitives.canvas import canvas_from_report, canvas_jpeg, render_jpegs

        steer = self.root / "steer" / row["id"]
        start = Image.open(steer / "start.jpg").convert("RGB")
        canvas = canvas_from_report(report)
        drawn = (
            render_jpegs(self.renderer(), start, canvas)
            if canvas is not None
            else {"canvas": canvas_jpeg(start, None)}  # no mark: the frame itself, as in eval
        )
        images = []
        for key in self.prefix_keys:
            if key == "goal":
                path = steer / "goal.png"
                images.append(prefix_image(Image.open(path)) if path.exists() else None)
            else:
                images.append(prefix_image(decode(drawn[key])) if key in drawn else None)
        return images

    # ---------------------------------------------------------------------- sample

    def __getitem__(self, idx):
        i, start = self.windows[idx]
        row = self.rows[i]
        spec = self.platform
        end = min(start + NUM_FRAMES, row["end"])
        n = end - start
        with h5py.File(row["hdf5"], "r") as f:
            g = f[row["group"]] if row.get("group") else f
            state = spec.read_state(g, start, end)
            if spec.action_is_next_state:
                # action t = state of row t + 1: one vector, rows [start, end) of which the
                # first is the proprio; the window's targets are rows 1..32
                action = state
            else:
                # action t = command of row t: rows [start, end), the proprio is state[0]
                action = spec.read_action(g, start, end)
            rows = [start + min(k, n - 1) for k in self.video_indices]  # past the end: last row
            if spec.read_window_frames is not None:
                cams = spec.read_window_frames(g, rows)
            else:
                cams = [spec.read_frames(g, r) for r in rows]
            frames = [layout_frame(c, spec.layout) for c in cams]
        if n < NUM_FRAMES:
            pad = lambda x: np.concatenate([x, np.repeat(x[-1:], NUM_FRAMES - n, axis=0)], axis=0)  # noqa: E731
            state, action = pad(state), pad(action)
        proprio, state_mask = map_to_unify(
            self.state_normalizer.normalize(state[0:1]), self.state_index, UNIFY_DIM
        )
        action, dim_mask = map_to_unify(
            self.normalizer.normalize(action), self.dst_index, UNIFY_DIM
        )
        dim_mask = torch.from_numpy(dim_mask)
        if spec.action_is_next_state:
            targets = action[1:NUM_FRAMES]
            time_valid = torch.tensor([t + 1 < n for t in range(self.num_action_steps)])
        else:
            targets = action[0 : NUM_FRAMES - 1]
            time_valid = torch.tensor([t < n for t in range(self.num_action_steps)])
        report = json.loads((self.root / "steer" / row["id"] / "steer.json").read_text())
        return {
            "video": frames,
            "vace_video": None,
            "first_frame_image": [frames[0]],
            "action": torch.from_numpy(targets.astype(np.float32)),
            "action_mask": time_valid[:, None] & dim_mask[None, :],
            "video_mask": torch.tensor([k < n for k in self.video_indices]),
            "proprio": torch.from_numpy(proprio.astype(np.float32)),
            "proprio_mask": torch.from_numpy(state_mask)[None, :].clone(),
            "prompt": wrap_prompt(self.text(row, report)),
            "prefix_images": self.prefix_images(row, report),
            "episode_path": row["hdf5"] + (f"#{row['group']}" if row.get("group") else ""),
            "start_frame": start,
            "end_frame": end,
            "task_name": row["task"],
            "subtask_id": row["id"],
        }
