"""Inject episode A's recorded encoder frames once and observe actual VAE inputs."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch


class VisualWarmStart:
    def __init__(self, request_file, policy):
        self.request_file = Path(request_file)
        self.digests = None
        self.request = None
        encode = policy.model._encode_video_latents

        def record_window(video, *args, **kwargs):
            if video.shape[0:3] != (1, 3, 13):
                raise ValueError(f"Unexpected Long-WAM VAE input {video.shape}")
            frames = video[0].transpose(0, 1).detach().float().cpu().contiguous().numpy()
            self.digests = np.array([sha256(f.tobytes()).hexdigest() for f in frames])
            return encode(video, *args, **kwargs)

        policy.model._encode_video_latents = record_window

    def reset(self, seed):
        self.digests = None
        self.request = json.loads(self.request_file.read_text())
        if self.request["seed"] != seed:
            raise ValueError("Visual history is bound to another episode")

    def initialize(self, buffer, current, instruction):
        request = self.request
        if request is None or buffer or instruction != request["instruction"]:
            raise ValueError("Unexpected warm-start state or task")
        if request["bundle"]:
            path = Path(request["bundle"])
            with np.load(path, allow_pickle=False) as archive:
                if set(archive.files) != {"frames", "steps", "recorded_ns", "simulation_seconds"}:
                    raise ValueError("Unexpected visual history fields")
                frames = archive["frames"]
                if not (
                    0 < len(frames) < buffer.maxlen and frames.shape[1:] == tuple(current.shape)
                ):
                    raise ValueError("Invalid visual tail length or frame shape")
                if not np.all(np.diff(archive["steps"]) == 1):
                    raise ValueError("Visual history is discontinuous")
                buffer.extend(torch.from_numpy(frames).to(current).unbind())
        self.request = None
