"""Training dataset over convert.py output, producing upstream LatentLeRobotDataset tensors
(latents, text_emb, actions, actions_mask) plus `prefix_latents` [C, P, h, w].

Action processing follows upstream `_action_post_process` (robotwin_tshape) line by line:
poses relative to the sample's first action, 16 zero rows for the first latent frame,
quantile normalization, mapping into the 30-d layout.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from scipy.spatial.transform import Rotation as R


def get_relative_pose(pose):
    """Upstream get_relative_pose: translation and rotation relative to the first row."""
    rot = R.from_quat(pose[:, 3:7])
    first = R.from_quat(np.tile(pose[:1, 3:7], (pose.shape[0], 1)))
    rel_rot = (first.inv() * rot).as_quat()
    return np.concatenate([pose[:, :3] - pose[:1, :3], rel_rot], axis=1)


def has_prefix(row, keys):
    return all(k in row["prefix"] for k in keys)


class G1PrefixLatentDataset(torch.utils.data.Dataset):
    """config fields used: dataset_path, empty_emb_path, cfg_prob, obs_cam_keys, norm_stat,
    inverse_used_action_channel_ids, prefix_keys (list), prefix_drop_prob, prefix_missing
    ('skip' sample | 'drop' the missing images), tasks (optional list), text_source
    ('lrich' | 'lcoord': the marks as text coordinates, convert.py lcoord) and
    text_fallback_prob (with lcoord, the chance of using the L_rich text instead; samples
    without marks always do)."""

    def __init__(self, config):
        self.config = config
        self.root = Path(config.dataset_path)
        rows = [json.loads(x) for x in (self.root / "index.jsonl").read_text().splitlines()]
        if getattr(config, "tasks", None):
            rows = [r for r in rows if r["task"] in set(config.tasks)]
        self.prefix_keys = list(config.prefix_keys)
        if config.prefix_missing == "skip":
            rows = [r for r in rows if has_prefix(r, self.prefix_keys)]
        self.rows = rows
        self.empty_emb = torch.load(config.empty_emb_path, weights_only=False)
        self.q01 = np.array(config.norm_stat["q01"], dtype="float")[None]
        self.q99 = np.array(config.norm_stat["q99"], dtype="float")[None]
        self.cams = config.obs_cam_keys
        self.text_source = getattr(config, "text_source", "lrich")
        self.text_fallback_prob = getattr(config, "text_fallback_prob", 0.0)
        self.lcoord = {}
        if self.text_source == "lcoord":
            lines = (self.root / "lcoord.jsonl").read_text().splitlines()
            self.lcoord = {r["id"]: r["text_key"] for r in map(json.loads, lines)}

    def __len__(self):
        return len(self.rows)

    def _video(self, sample):
        lst = []
        for key in self.cams:
            d = sample["latents"][key]
            lst.append(
                rearrange(
                    d["latent"],
                    "(f h w) c -> f h w c",
                    f=d["latent_num_frames"],
                    h=d["latent_height"],
                    w=d["latent_width"],
                )
            )
        wrist = torch.cat(lst[1:], dim=2)
        return torch.cat([wrist, lst[0]], dim=1)  # f H W c, head below the wrists (T shape)

    def _actions(self, sample):
        start, ids = sample["start_frame"], sample["frame_ids"]
        action = sample["actions"][int(ids[0] - start) :]
        stride = ids[1] - ids[0]
        action = np.concatenate(
            [
                get_relative_pose(action[:, :7]),
                action[:, 7:8],
                get_relative_pose(action[:, 8:15]),
                action[:, 15:16],
            ],
            axis=1,
        )
        action = np.pad(action, ((stride * 4, 0), (0, 0)))
        n_lat = (len(ids) - 1) // 4 + 1
        action = action[: n_lat * stride * 4]
        assert action.shape[0] == n_lat * stride * 4, (sample["frame_ids"], action.shape)
        mask = np.ones_like(action, dtype=bool)
        action = np.pad(action, ((0, 0), (0, 1)))[:, self.config.inverse_used_action_channel_ids]
        mask = np.pad(mask, ((0, 0), (0, 1)))[:, self.config.inverse_used_action_channel_ids]
        action = (action - self.q01) / (self.q99 - self.q01 + 1e-6) * 2.0 - 1.0
        action = np.clip(action, -1.5, 1.5)
        action = rearrange(action, "(f n) c -> c f n 1", f=n_lat)
        mask = rearrange(mask, "(f n) c -> c f n 1", f=n_lat)
        action = action * mask
        return torch.from_numpy(action).float(), torch.from_numpy(mask).bool()

    def __getitem__(self, idx):
        row = self.rows[idx]
        sample = torch.load(self.root / row["file"], weights_only=False)
        key = row["text_key"]
        if self.lcoord.get(row["id"]) and random.random() >= self.text_fallback_prob:
            key = self.lcoord[row["id"]]
        text_emb = torch.load(self.root / "text" / f"{key}.pt", weights_only=False)
        if random.random() < self.config.cfg_prob:
            text_emb = self.empty_emb
        keys = [k for k in self.prefix_keys if k in sample["prefix"]]
        if random.random() < self.config.prefix_drop_prob:
            keys = []
        c = sample["latents"][self.cams[0]]["latent"].shape[-1]
        h, w = (
            sample["latents"][self.cams[0]]["latent_height"],
            sample["latents"][self.cams[0]]["latent_width"],
        )
        prefix = (
            torch.stack([sample["prefix"][k] for k in keys], dim=1)
            if keys
            else torch.zeros(c, 0, h, w, dtype=torch.bfloat16)
        )
        actions, mask = self._actions(sample)
        return dict(
            latents=self._video(sample).permute(3, 0, 1, 2),  # C F H W
            text_emb=text_emb,
            actions=actions,
            actions_mask=mask,
            prefix_latents=prefix,
        )
