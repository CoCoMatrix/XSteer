"""Episode videos for evaluation review: every executed step, all standard cameras tiled.

Frames go to the system `ffmpeg` (H.264, yuv420p) through a pipe, so no Python video
dependency is needed in simulator environments.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def _resize(image: np.ndarray, height: int) -> np.ndarray:
    """Nearest-neighbour resize to `height`, keeping the aspect ratio (no extra deps)."""
    h, w = image.shape[:2]
    if h == height:
        return image
    width = max(1, round(w * height / h))
    rows = (np.arange(height) * h / height).astype(int)
    cols = (np.arange(width) * w / width).astype(int)
    return image[rows][:, cols]


def tile(images: dict[str, np.ndarray], height: int = 360) -> np.ndarray:
    """The first camera large on the left, the others stacked at half height on the right."""
    frames = list(images.values())
    main = _resize(frames[0], height)
    if len(frames) == 1:
        return main
    small = [_resize(f, height // 2) for f in frames[1:3]]
    width = max(f.shape[1] for f in small)
    column = np.zeros((height, width, 3), np.uint8)
    for i, f in enumerate(small):
        column[i * (height // 2) : i * (height // 2) + f.shape[0], : f.shape[1]] = f
    return np.concatenate([main, column], axis=1)


class EpisodeVideo:
    def __init__(self, path: Path, fps: float = 25.0, height: int = 360, *, grid: bool = False):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("episode videos need the ffmpeg executable on PATH")
        self.path, self.fps, self.height = Path(path), fps, height
        self.grid = grid
        self.process: subprocess.Popen | None = None
        self.size: tuple[int, int] | None = None

    def add(self, obs: dict[str, Any]) -> None:
        if self.grid:
            a, b, c, d = obs["images"].values()
            tiled = np.vstack((np.hstack((a, b)), np.hstack((c, d))))
        else:
            tiled = tile(obs["images"], self.height)
        frame = np.ascontiguousarray(tiled, dtype=np.uint8)
        if self.process is None:
            h, w = frame.shape[:2]
            self.size = (w - w % 2, h - h % 2)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.process = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{self.size[0]}x{self.size[1]}", "-r", str(self.fps), "-i", "-",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(self.path)],
                stdin=subprocess.PIPE,
            )  # fmt: skip
        w, h = self.size
        self.process.stdin.write(frame[:h, :w].tobytes())

    def close(self) -> Path | None:
        if self.process is None:
            return None
        self.process.stdin.close()
        if self.process.wait():
            raise RuntimeError(f"ffmpeg failed writing {self.path}")
        return self.path
