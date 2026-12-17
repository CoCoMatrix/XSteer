"""Compose frozen episode-A anchors with the native current-episode observation window."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from PIL import Image


class PersistentWindow:
    """Platform-independent composition after camera preprocessing and native time sampling."""

    def __init__(self, request_file, policy, history):
        self.request_file = Path(request_file)
        self.history = history
        self.anchors = None
        self.digests = None
        self.step = None
        self.metadata = {}
        encode = policy.model._encode_video_latents

        def encode_persistent(video, *args, **kwargs):
            if video.shape[:3] != (1, 3, 13) or self.anchors is None:
                raise ValueError(f"Unexpected native observation window {video.shape}")
            # Native sampling already applied repeat-oldest padding and stride four.
            combined = torch.cat((self.anchors.to(video), video[:, :, -9:]), dim=2)
            if (
                combined.dtype != video.dtype
                or combined.shape != video.shape
                or self.digests is not None
            ):
                raise ValueError("Invalid persistent window or duplicate VAE call")
            frames = combined[0].transpose(0, 1).detach().float().cpu().contiguous().numpy()
            low, high = float(frames.min()), float(frames.max())
            if not (-1 <= low <= high <= 1):
                raise ValueError("Invalid normalized VAE input")
            self.digests = np.array([sha256(f.tobytes()).hexdigest() for f in frames])
            dest = self.history.directory / "vae_windows"
            dest.mkdir(exist_ok=True)
            image = np.rint((frames.transpose(0, 2, 3, 1) + 1) * 127.5).astype(np.uint8)
            # Left to right, then top to bottom. Slots 0–3 are anchors, 4–12 are B.
            h, w = image.shape[1:3]
            canvas = np.zeros((3 * h, 5 * w, 3), np.uint8)
            for i, f in enumerate(image):
                y, x = divmod(i, 5)
                canvas[y * h : (y + 1) * h, x * w : (x + 1) * w] = f
            Image.fromarray(canvas).save(dest / f"{self.step:06}.png", compress_level=1)
            self.metadata = dict(
                vae_dtype=str(combined.dtype),
                vae_shape=np.array(combined.shape),
                vae_range=np.array([low, high]),
            )
            return encode(combined, *args, **kwargs)

        policy.model._encode_video_latents = encode_persistent

    def reset(self, seed):
        self.anchors = None
        self.digests = None
        self.metadata = {}
        self.request = json.loads(self.request_file.read_text())
        if self.request["seed"] != seed:
            raise ValueError("Visual anchors belong to another scene")

    def initialize(self, buffer, current, instruction):
        r = self.request
        if buffer or instruction != r["instruction"] or self.anchors is not None:
            raise ValueError("Unexpected persistent episode boundary")
        path = Path(r["bundle"])
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != {"frames", "steps", "simulation_seconds"} or f["frames"].shape != (
                4,
                *current.shape,
            ):
                raise ValueError("Expected four canonical visual anchors")
            self.anchors = torch.from_numpy(f["frames"]).to(current).transpose(0, 1).unsqueeze(0)
        self.request = None
