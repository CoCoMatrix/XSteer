"""SimpleICL (github simpleicl/simple-icl @ee1e184) fine-tuned by xsteer, behind the xsteer policy interface.

Currently: LIBERO with the run `libero-shared_ctx-5ep` (shared_ctx recipe on openpi LIBERO). The
model, processor and normalisation come from the run's saved config.yaml / dataset_stats.json; the weights
from `checkpoint` (weights/step_*.pt, LoRA + action expert + proprio encoder).

Inputs, matching how the training set was built (methods/simpleicl/prepare_libero.py, configs/data/xsteer_libero.yaml):
- images: front (agentview) and wrist. The openpi LIBERO frames are the raw renders rotated by 180 deg; our
  observations are upright, so the two differ by a left-right flip. Each view is flipped, resized
  256->224 (torchvision Resize, bilinear, antialias, as the training transform), concatenated
  [front | wrist] -> 224x448, scaled to [-1, 1]. No channel swap (the upstream RoboTwin deploy swaps
  RGB->BGR for its own data; ours is RGB end to end).
- state (8): eef xyz, eef axis-angle (robosuite quat2axisangle of the wxyz quaternion), 2 finger qpos.
- demo (in-context video): obs["demo"]["uri"] when the entry carries one (Imitate track, imitate-eval
  branch); those videos are upright renders, so they are flipped left-right like the live views
  (`demo_flip`). Otherwise looked up by instruction in `demos` (the first training episode of the
  entry's base task, already in the training orientation). Encoded once per video with upstream
  _prepare_video_all_latents (16 frames, video_all_size from the config).
Output (7): OSC delta xyz / axis-angle in [-1, 1] -> x OSC output_max; gripper -1 open, +1 close.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any

import numpy as np
from xsteer.interface.policy_eval import PolicyModel

OSC_SCALE = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])  # robosuite OSC_POSE output_max


def axis_angle(quat: np.ndarray) -> np.ndarray:
    """robosuite quat2axisangle of a wxyz quaternion."""
    w, v = float(np.clip(quat[0], -1, 1)), np.asarray(quat[1:], dtype=np.float64)
    den = np.sqrt(1 - w * w)
    return np.zeros(3) if np.isclose(den, 0) else v * 2 * np.arccos(w) / den


def xyzw(quat) -> np.ndarray:
    """Standard quaternions are wxyz; the RoboCasa365 LeRobot datasets store robosuite xyzw."""
    return np.asarray(quat, dtype=np.float64).reshape(4)[[1, 2, 3, 0]]


def opening(close: float) -> np.ndarray:
    """Gripper opening of a command that is -1 open, +1 close."""
    return np.array([(1 - np.clip(close, -1, 1)) / 2])


PLATFORMS = ("libero", "robocasa365", "robotwin")


class Model(PolicyModel):
    """platform=libero: see the module docstring.

    platform=robocasa365 (run robocasa365-shared_ctx-30k, official v1.0 target LeRobot data):
    views left/wrist/right as in configs/data/xsteer_robocasa365.yaml (concat_multi_camera robotwin):
    each Resize to 240x320, then agentview_left 256x320 on top, eye_in_hand | agentview_right 128x160
    below (384x320); upright, no flip (env images match the dataset videos). State 16 = base xyz,
    base quat xyzw, eef xyz and quat xyzw relative to the base, 2 finger qpos (dataset order); action
    12 = base motion 4, control mode (+1 base, -1 arm), OSC delta 6 in [-1, 1], gripper (+1 close).
    Demos are not flipped (set demo_flip=false).
    """

    action_type = "delta_ee"

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        if config["simpleicl_src"] not in sys.path:
            sys.path.insert(0, config["simpleicl_src"])
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from simpleicl.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        from simpleicl.utils.config_resolvers import register_default_resolvers

        register_default_resolvers()
        self.torch = torch
        self.platform = config.get("platform")
        if self.platform not in PLATFORMS:
            raise ValueError(f"platform must be one of {PLATFORMS}")
        # platform=robotwin (run robotwin-shared_ctx-5ep, official clean_50 aloha-agilex data):
        # head on top (256x320), left | right wrist below (128x160 each), each first resized to
        # 240x320, upright; state and action are the 14-value joint vector (left arm 6, left
        # gripper, right arm 6, right gripper), the action being the next vector (absolute targets).
        if self.platform == "robotwin":
            self.action_type = "joint"
        run = config["run_dir"]
        cfg = OmegaConf.load(f"{run}/config.yaml")
        data = cfg.data.train
        model_cfg = cfg.model
        model_cfg.load_text_encoder = True
        model_cfg.model_id = model_cfg.tokenizer_model_id = config["wan_model_dir"]
        model_cfg.redirect_common_files = False
        model_cfg.action_dit_pretrained_path = None
        dtype = torch.bfloat16
        self.device = config.get("device") or "cuda"
        model = instantiate(model_cfg, model_dtype=dtype, device=self.device)
        model.load_checkpoint(config["checkpoint"])
        self.model = model.to(self.device).eval()
        self.processor = instantiate(data.processor).eval()
        self.processor.set_normalizer_from_stats(
            load_dataset_stats_from_json(f"{run}/dataset_stats.json")
        )
        self.size = tuple(data.shape_meta.images[0].shape[1:])  # (224, 224)
        self.video_all_size = list(data.video_all_size)
        self.video_all_frames = int(data.video_all_num_frames)
        self.action_horizon = int(data.num_frames) - 1  # 32
        self.replan_steps = int(config.get("replan_steps") or 8)
        self.num_inference_steps = int(config.get("num_inference_steps") or 10)
        self.base_seed = int(config.get("seed", 0))
        self.demos = json.load(open(config["demos"]))["demos"] if config.get("demos") else {}
        self._demos_norm = {self._norm(k): v for k, v in self.demos.items()}
        # Demos found through the `demos` table are in the training orientation by default (openpi
        # episodes). Set demos_transform=true when the table points at upright or non-square videos
        # (e.g. human-hand train videos): they then get the same flip / letterbox as obs demos.
        self.demos_transform = str(config.get("demos_transform", False)).lower() in (
            "1",
            "true",
            "yes",
        )
        # Text given to the model instead of the observation's instruction (the demo lookup still
        # uses the observation's instruction). Imitate entries already carry the Instruct prompt,
        # so this is only for the generic-prompt ablation (prompt_override=imitate).
        self.prompt_override = str(config.get("prompt_override") or "").strip()
        if self.prompt_override == "imitate":  # --set cannot carry spaces
            self.prompt_override = "Follow the demonstration."
        self.demo_flip = bool(config.get("demo_flip", True))
        # Non-square demos (e.g. 1344x768 human videos) are letterboxed to a square before the
        # upstream centre crop, so nothing at the sides is cut off.
        self.demo_pad_square = bool(config.get("demo_pad_square", True))
        self._demo_cache: dict[str, Any] = {}
        self._episode_seed = self.base_seed
        self._calls = 0
        # Optional attention visualisation (upstream AttentionVisualizationCollector): with
        # attention_dir set, every episode writes Q-Former/DiT attention over its demo video to
        # <attention_dir>/<episode>/attention/. Use one sim worker per server when enabled.
        self._attn = None
        self._attn_dir = str(config.get("attention_dir") or "").strip()
        self._attn_episode = 0
        self._attn_open = False
        self._last_demo_path = None
        if self._attn_dir:
            import atexit
            import signal
            import sys as _sys

            # Extra site directory for the collector's plotting deps (matplotlib), if not installed.
            deps = str(config.get("attention_pydeps") or "")
            if deps and deps not in _sys.path:
                _sys.path.append(deps)
            os.environ.setdefault("MPLBACKEND", "Agg")
            from simpleicl.utils.attention_visualization import AttentionVisualizationCollector

            self._attn = AttentionVisualizationCollector(self.model, save_stats=True, fps=8)
            atexit.register(self._attn_finish)
            previous = signal.getsignal(signal.SIGTERM)

            def on_term(signum, frame):
                self._attn_finish()
                if callable(previous):
                    previous(signum, frame)
                raise SystemExit(0)

            signal.signal(signal.SIGTERM, on_term)
        if not 1 <= self.replan_steps <= self.action_horizon:
            raise ValueError("replan_steps must be in [1, action_horizon]")

    def reset(self, seed: int | None = None) -> None:
        self._attn_finish()
        self._episode_seed = self.base_seed if seed is None else int(seed)
        self._calls = 0

    def _attn_finish(self) -> None:
        if self._attn is not None and self._attn_open:
            self._attn_open = False
            # The collector's finish_episode renders whole-episode overlay videos, which blocks the
            # server for minutes (the eval client times out). Per-replan stats and plots are already
            # written by finish_replan; overlays are made offline, so only reset the state here.
            try:
                self._attn.abort_replan()
                self._attn.output_dir = None
                self._attn.condition_video_path = None
                self._attn.condition_frames = []
                self._attn._replans = []
            except Exception as exc:  # visualisation must never break the eval
                print(f"attention finish failed: {exc!r}", flush=True)

    @staticmethod
    def _flipped(path: str, flip: bool = True, pad_square: bool = True) -> str:
        """A copy of `path` (cached under /tmp), keeping every frame: flipped left-right if `flip`,
        letterboxed (black bars) to a square if `pad_square` and the video is not square."""
        import hashlib
        import os

        import av

        key = f"{path}|flip={flip}|pad={pad_square}"
        out = f"/tmp/simpleicl_demo_{hashlib.sha1(key.encode()).hexdigest()[:16]}.mp4"
        if os.path.exists(out):
            return out
        tmp = f"{out}.{os.getpid()}.part.mp4"
        with av.open(path) as src, av.open(tmp, "w") as dst:
            ins = src.streams.video[0]
            ost = dst.add_stream("libx264", rate=ins.average_rate or 20)
            w, h = ins.codec_context.width, ins.codec_context.height
            side = max(w, h) if pad_square else None
            ost.width, ost.height = (side, side) if side else (w, h)
            ost.pix_fmt = "yuv420p"
            ost.options = {"crf": "10"}
            for frame in src.decode(ins):
                img = frame.to_ndarray(format="rgb24")
                if flip:
                    img = img[:, ::-1]
                if side and (w, h) != (side, side):
                    canvas = np.zeros((side, side, 3), np.uint8)
                    y0, x0 = (side - h) // 2, (side - w) // 2
                    canvas[y0 : y0 + h, x0 : x0 + w] = img
                    img = canvas
                img = np.ascontiguousarray(img)
                for packet in ost.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                    dst.mux(packet)
            for packet in ost.encode():
                dst.mux(packet)
        os.replace(tmp, out)
        return out

    @staticmethod
    def _norm(text: str) -> str:
        # LIBERO gives scene tasks as e.g. "LIVING ROOM SCENE2 put both ..."; the training text
        # has no scene prefix, so drop it for the demo lookup (the prompt itself is unchanged).
        text = re.sub(r"^(?:[a-z]+ )+scene\d+ ", "", str(text).lower())
        return " ".join(text.replace(".", " ").replace(",", " ").split())

    def _demo(self, instruction: str, demo: dict | None = None):
        if demo and demo.get("uri"):
            if self.demo_flip or self.demo_pad_square:
                path = self._flipped(demo["uri"], self.demo_flip, self.demo_pad_square)
            else:
                path = demo["uri"]
        else:
            path = self.demos.get(instruction) or self._demos_norm.get(self._norm(instruction))
            if path is not None and self.demos_transform:
                path = self._flipped(path, self.demo_flip, self.demo_pad_square)
        if path is None:
            raise KeyError(f"no demo video for instruction {instruction!r}")
        self._last_demo_path = path
        if path not in self._demo_cache:
            from simpleicl.evaluation.policy.deploy_policy import _prepare_video_all_latents

            p = next(self.model.parameters())
            self._demo_cache[path] = _prepare_video_all_latents(
                self.model,
                path,
                self.video_all_size,
                str(p.device),
                p.dtype,
                num_frames=self.video_all_frames,
            )
        return self._demo_cache[path]

    def _image(self, obs) -> Any:
        torch = self.torch
        import torchvision.transforms.functional as F

        if self.platform in ("robocasa365", "robotwin"):
            bilinear = F.InterpolationMode.BILINEAR

            def view(key, size):
                img = np.ascontiguousarray(np.asarray(obs["images"][key])[..., :3])
                t = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
                t = F.resize(t, [240, 320], interpolation=bilinear, antialias=True)
                return F.resize(t, size, interpolation=bilinear, antialias=True)

            if self.platform == "robotwin":
                top = view("head", [256, 320])
                bottom = torch.cat(
                    [view("left_wrist", [128, 160]), view("right_wrist", [128, 160])], dim=-1
                )
            else:
                top = view("left", [256, 320])
                bottom = torch.cat([view("wrist", [128, 160]), view("right", [128, 160])], dim=-1)
            x = torch.cat([top, bottom], dim=-2).clamp_(0, 1).mul_(2).sub_(1).unsqueeze(0)
            return x.to(device=self.model.device, dtype=self.model.torch_dtype)
        views = []
        for key in ("front", "wrist"):
            img = np.ascontiguousarray(
                np.asarray(obs["images"][key])[:, ::-1, :3]
            )  # left-right flip
            t = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
            views.append(
                F.resize(
                    t, list(self.size), interpolation=F.InterpolationMode.BILINEAR, antialias=True
                )
            )
        x = torch.cat(views, dim=-1).clamp_(0, 1).mul_(2).sub_(1).unsqueeze(0)
        return x.to(device=self.model.device, dtype=self.model.torch_dtype)

    def _state(self, obs):
        torch = self.torch
        s = obs["state"]
        if self.platform == "robotwin":
            vec = np.concatenate(
                [
                    np.asarray(s[f"{arm}_{k}"], dtype=np.float64).reshape(-1)
                    for arm in ("left", "right")
                    for k in ("joint_pos", "gripper")
                ]
            )
            assert vec.shape == (14,), vec.shape
            key = self.processor.shape_meta["state"][0]["key"]
            batch = {"state": {key: torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0)}}
            batch = self.processor.normalizer.forward(self.processor.action_state_transform(batch))
            return batch["state"][key]
        pose = np.asarray(s["ee_pose"], dtype=np.float64)
        fingers = np.asarray(s["gripper_qpos"], dtype=np.float64).reshape(2)
        if self.platform == "robocasa365":
            base = np.asarray(s["base_pose"], dtype=np.float64).reshape(7)
            vec = np.r_[base[:3], xyzw(base[3:]), pose[:3], xyzw(pose[3:]), fingers]
        else:
            vec = np.r_[pose[:3], axis_angle(pose[3:]), fingers]
        key = self.processor.shape_meta["state"][0]["key"]
        batch = {"state": {key: torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0)}}
        batch = self.processor.normalizer.forward(self.processor.action_state_transform(batch))
        return batch["state"][key]

    def act(self, obs: dict[str, Any]) -> list[dict[str, Any]]:
        torch = self.torch
        from simpleicl.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

        instruction = str(obs.get("instruction") or "").strip()
        seed = self._episode_seed * 1000 + self._calls
        latents = self._demo(instruction, obs.get("demo"))
        if self._attn is not None:
            import re as _re
            from pathlib import Path as _Path

            if not self._attn_open:
                self._attn_episode += 1
                slug = _re.sub(r"[^a-z0-9]+", "_", instruction.lower())[:60].strip("_")
                out = (
                    _Path(self._attn_dir)
                    / f"{os.getpid()}-{self._attn_episode:03d}-seed{self._episode_seed}-{slug}"
                )
                out.mkdir(parents=True, exist_ok=True)
                (out / "episode.json").write_text(
                    json.dumps(
                        {
                            "instruction": instruction,
                            "seed": self._episode_seed,
                            "demo": self._last_demo_path,
                            "demo_ref": obs.get("demo"),
                        }
                    )
                )
                self._attn.start_episode(out, self._last_demo_path)
                self._attn_open = True
            view = next(iter(obs["images"].values()))
            self._attn.start_replan(
                observation=np.asarray(view)[..., :3],
                sim_step=self._calls,
                video_all_latents=latents,
            )
        self._calls += 1
        with torch.no_grad():
            pred = self.model.infer_action(
                prompt=DEFAULT_PROMPT.format(task=self.prompt_override or instruction),
                input_image=self._image(obs),
                action_horizon=self.action_horizon,
                proprio=self._state(obs),
                num_inference_steps=self.num_inference_steps,
                seed=seed,
                video_all_latents=latents,
            )
        if self._attn is not None:
            try:
                self._attn.finish_replan()
            except Exception as exc:
                self._attn.abort_replan()
                print(f"attention replan failed: {exc!r}", flush=True)
        action = pred["action"]
        if action.ndim == 2:
            action = action.unsqueeze(0)
        key = self.processor.shape_meta["action"][0]["key"]
        norm = self.processor.normalizer.normalizers["action"][key]
        chunk = norm.backward(action.to(dtype=torch.float32, device="cpu")).numpy()[0][
            : self.replan_steps
        ]
        if not np.isfinite(chunk).all():
            raise ValueError("non-finite SimpleICL action")
        if self.platform == "robotwin":
            return [
                {
                    "left_joint_pos": a[0:6].astype(np.float64),
                    "left_gripper": np.clip(a[6:7], 0, 1).astype(np.float64),
                    "right_joint_pos": a[7:13].astype(np.float64),
                    "right_gripper": np.clip(a[13:14], 0, 1).astype(np.float64),
                }
                for a in chunk
            ]
        if self.platform == "robocasa365":
            return [
                {
                    "delta_pose": np.clip(a[5:11], -1, 1) * OSC_SCALE,
                    "gripper": np.array([0.0 if a[11] > 0 else 1.0]),
                    "base_motion": np.clip(a[0:4], -1, 1),
                    "base_mode": np.array([1.0 if a[4] > 0 else 0.0]),
                }
                for a in chunk
            ]
        return [
            {"delta_pose": np.clip(a[:6], -1, 1) * OSC_SCALE, "gripper": opening(a[6])}
            for a in chunk
        ]
