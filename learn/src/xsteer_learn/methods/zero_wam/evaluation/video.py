"""Sample demonstration frames in RGB, before the frozen VAE."""
from pathlib import Path
import subprocess
import numpy as np
from .plan import check


def demo_frames(path, platform):
    if platform == "robotwin":
        import av
        import imageio_ffmpeg

        with av.open(str(path)) as clip:
            fps = float(clip.streams.video[0].average_rate)
        check(np.isfinite(fps) and fps > 0, "Invalid video rate")
        raw = subprocess.check_output([
            imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-threads", "2",
            "-i", str(path), "-an", "-vf", "scale=480:320:flags=bilinear",
            "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
        pixels = np.frombuffer(raw, np.uint8).reshape(-1, 320, 480, 3)
        count = max(1, int(round(len(pixels) / fps * 12)))
        ids = np.unique(np.clip(np.floor(np.arange(count) * fps / 12).astype(int), 0, len(pixels) - 1))
        check(len(pixels) > 0, "Empty RoboTwin demonstration")
        return pixels[ids]

    if platform == "libero":
        import av
        with av.open(str(path)) as video:
            frames = [f.reformat(width=128, height=128, format="rgb24").to_ndarray()
                      for f in video.decode(video=0)]
        check(len(frames) >= 33, "Short LIBERO demonstration")
        return np.stack([frames[i] for i in np.linspace(0, len(frames) - 1, 33, dtype=int)])

    if platform == "robocasa_gr1":
        import imageio_ffmpeg
        raw = subprocess.check_output([
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror", "-threads", "1",
            "-i", str(path), "-an", "-filter_threads", "1", "-vf", "scale=128:128:flags=area",
            "-threads", "1", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
        pixels = np.frombuffer(raw, np.uint8).reshape(-1, 128, 128, 3)
        check(len(pixels) >= 2, "Invalid GR1 demonstration")
        return pixels[np.linspace(0, len(pixels) - 1, 33).round().astype(int)]

    import cv2
    reader = cv2.VideoCapture(str(Path(path)))
    try:
        total = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        check(reader.isOpened() and total >= 33, "Need at least 33 decoded frames")
        ids = set(np.linspace(0, total - 1, 33, dtype=int))
        frames = []
        for index in range(total):
            ok, frame = reader.read()
            check(ok, "Failed to decode demonstration")
            if index in ids:
                resized = cv2.resize(frame, (128, 128), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        return np.stack(frames)
    finally:
        reader.release()
