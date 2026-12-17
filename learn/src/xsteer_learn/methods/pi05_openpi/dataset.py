"""Read existing, verified CPFS data. Never writes to source directories."""

import hashlib
import io
import json
import math
import threading
from bisect import bisect_right
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .conditioning import resize_rgb
from .paths import remap_index

JOINTS = [*range(6), *range(7, 13)]
GR1_STATE_COLUMNS = [*range(7), *range(22, 29), *range(41, 44)]
GR1_ACTION_COLUMNS = [*range(13), *range(22, 35)]


@lru_cache(maxsize=384)
def video_chunk(path, chunk, count):
    """Decode a 64-frame block once, then reuse its exact resized frames."""
    import av

    first = chunk * 64
    last = min(first + 64, count) - 1
    found = {}
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        if stream.frames and stream.frames != count:
            raise ValueError("Video frame count mismatch")
        rate = stream.average_rate
        if not rate:
            raise ValueError("Unsupported video clock")
        # Frame 0 is the first presented frame; some encoders start at a nonzero pts.
        start = stream.start_time or 0
        target = start + int(first / rate / stream.time_base)
        video.seek(target, stream=stream, backward=True)
        for frame in video.decode(stream):
            if frame.pts is None:
                raise ValueError("Video frame has no timestamp")
            position = float((frame.pts - start) * stream.time_base * rate)
            idx = round(position)
            if abs(position - idx) > 0.05:
                raise ValueError("Nonuniform video timestamps")
            if first <= idx <= last:
                found[idx] = resize_rgb(frame.to_ndarray(format="rgb24"))
            if idx >= last:
                break
    if found.keys() != set(range(first, last + 1)):
        raise ValueError(f"Missing exact video frames in {path}")
    return found


def video_frames(path, wanted, count):
    chunks = {i: video_chunk(path, i, count) for i in {t // 64 for t in wanted}}
    return {t: chunks[t // 64][t] for t in wanted}


class EpochSampler:
    def __init__(self, length, batch, seed):
        self.length = length
        self.batch = batch
        self.seed = seed
        self.batches = length // batch
        if self.batches < 1:
            raise ValueError("Dataset smaller than global batch")
        self.epoch = None
        self.pool_index = None
        self.block = 64
        multiple = batch // math.gcd(batch, self.block)
        self.active_blocks = math.ceil(64 / multiple) * multiple
        self.pool_rows = self.active_blocks * self.block

    def ids(self, step):
        epoch, offset = divmod(step, self.batches)
        if epoch != self.epoch:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
            self.order = rng.permutation(self.length // self.block)
            self.rotation = int(rng.integers(self.length))
            self.epoch = epoch
            self.pool_index = None
        pool_index, left = divmod(offset * self.batch, self.pool_rows)
        if pool_index != self.pool_index:
            blocks = self.order[
                pool_index * self.active_blocks : (pool_index + 1) * self.active_blocks
            ]
            pool = (blocks[:, None] * self.block + np.arange(self.block)).ravel()
            if len(blocks) < self.active_blocks and (pool_index + 1) * self.active_blocks >= len(
                self.order
            ):
                pool = np.r_[pool, np.arange(len(self.order) * self.block, self.length)]
            pool = (pool + self.rotation) % self.length
            np.random.default_rng(
                np.random.SeedSequence([self.seed, epoch, pool_index, 193])
            ).shuffle(pool)
            self.pool = pool
            self.pool_index = pool_index
        result = self.pool[left : left + self.batch]
        if len(result) != self.batch:
            raise AssertionError("Sampler produced a partial batch")
        return result


class Dataset:
    def __init__(self, root, spec, workers=8):
        self.root = Path(root)
        self.spec = spec
        self.platform = spec["platform"]
        self.horizon = spec["action_horizon"]
        self.index = remap_index(
            json.loads((self.root / "dataset.json").read_text()), spec.get("path_map", [])
        )
        self.episodes = self.index["episodes"]
        self.conditions = self.index["stages"]
        self.cameras = tuple(self.index["cameras"])
        self.image_groups = OrderedDict()
        self.image_bytes = 0
        self.image_budget = 4 * 1024**3
        self.image_lock = threading.Lock()
        self.rows = []
        self.ends = [0]
        self.pool = ThreadPoolExecutor(max_workers=workers)
        for name, size in (
            ("numeric", 128),
            ("dojo_numeric", 128),
            ("dojo_layout", 128),
            ("canvas", 512),
        ):
            setattr(self, name, lru_cache(maxsize=size)(getattr(self, name)))
        for i, e in enumerate(self.episodes):
            for lo, hi, prompt, stage, end in e["windows"]:
                if not 0 <= lo < hi <= end <= e["frames"]:
                    raise ValueError("Invalid annotation interval")
                self.rows.append((i, lo, prompt, stage, end))
                self.ends.append(self.ends[-1] + hi - lo)
        if not self.rows:
            raise ValueError("No training samples")

    def __len__(self):
        return self.ends[-1]

    def locate(self, value):
        value = int(value)
        if not 0 <= value < len(self):
            raise IndexError(value)
        slot = bisect_right(self.ends, value) - 1
        i, lo, prompt, stage, end = self.rows[slot]
        return i, lo + value - self.ends[slot], prompt, stage, end

    def numeric(self, i):
        e = self.episodes[i]
        if self.platform in ("libero", "robotwin"):
            import h5py

            with h5py.File(e["file"], "r") as h:
                if self.platform == "robotwin":
                    state = np.asarray(h["joint_action/vector"], np.float32)
                    actions = state
                else:
                    d = h[f"data/{e['episode']}"]
                    obs = d["obs"]
                    state = np.concatenate(
                        [obs["ee_states"][:], obs["gripper_states"][:]], axis=1
                    ).astype(np.float32)
                    actions = np.asarray(d["actions"], np.float32)
        else:
            import pyarrow.parquet as pq

            if self.platform == "robodojo":
                base, frames, indices, states, acts = self.dojo_numeric(e["file"])
                lo = e["offset"] - base
                hi = lo + e["frames"]
                if not np.all(indices[lo:hi] == e["episode_index"]) or not np.array_equal(
                    frames[lo:hi], np.arange(e["frames"])
                ):
                    raise ValueError("Dojo episode alignment changed")
                state, actions = states[lo:hi], acts[lo:hi]
            else:
                table = pq.read_table(
                    e["file"],
                    columns=["observation.state", "action", "episode_index"],
                    use_threads=False,
                )
                if len(table) != e["frames"] or np.any(
                    table["episode_index"].to_numpy() != e["source_index"]
                ):
                    raise ValueError("Episode metadata mismatch")
                state = np.asarray(table["observation.state"].to_pylist(), np.float32)
                actions = np.asarray(table["action"].to_pylist(), np.float32)
                if self.platform != "robocasa_gr1" and "state_columns" in e:
                    state = state[:, e["state_columns"]]
                    actions = actions[:, e["action_columns"]]
                if self.platform == "robocasa_gr1":
                    if (
                        e["state_columns"] != GR1_STATE_COLUMNS
                        or e["action_columns"] != GR1_ACTION_COLUMNS
                    ):
                        raise ValueError("GR1 column schema mismatch")
                    state = state[:, e["state_columns"]]
                    actions = actions[:, e["action_columns"]]
        if state.shape != (e["frames"], self.spec["state_dim"]) or actions.shape != (
            e["frames"],
            self.spec["native_action_dim"],
        ):
            raise ValueError("Native state/action shape mismatch")
        if not np.isfinite(state).all() or not np.isfinite(actions).all():
            raise ValueError("Nonfinite native data")
        return state, actions

    def dojo_numeric(self, path):
        import pyarrow.parquet as pq

        tab = pq.read_table(
            path,
            columns=["index", "frame_index", "episode_index", "observation.state", "action"],
            use_threads=False,
        )
        idx = tab["index"].to_numpy()
        if not np.array_equal(idx, np.arange(len(idx)) + idx[0]):
            raise ValueError("Noncontiguous Dojo rows")
        return (
            idx[0],
            tab["frame_index"].to_numpy(),
            tab["episode_index"].to_numpy(),
            np.asarray(tab["observation.state"].to_pylist(), np.float32),
            np.asarray(tab["action"].to_pylist(), np.float32),
        )

    def dojo_layout(self, path):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        return np.r_[
            0, np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
        ]

    def dojo_image_group(self, path, group):
        import pyarrow.parquet as pq

        key = (path, group)
        # Serialize misses to bound transient Arrow buffers and avoid duplicate
        # row-group reads when several episodes share one Parquet row group.
        with self.image_lock:
            if key in self.image_groups:
                self.image_groups.move_to_end(key)
                return self.image_groups[key]
            result = pq.ParquetFile(path).read_row_group(
                group, columns=["observation.images.cam_high"], use_threads=False
            )["observation.images.cam_high"]
            if result.nbytes <= self.image_budget:
                while self.image_groups and self.image_bytes + result.nbytes > self.image_budget:
                    _, old = self.image_groups.popitem(last=False)
                    self.image_bytes -= old.nbytes
                self.image_groups[key] = result
                self.image_bytes += result.nbytes
            return result

    def canvas(self, stage):
        item = self.conditions[stage]
        overlay = Path(item["overlay"])
        source = overlay if overlay.is_file() else Path(item.get("source_overlay", overlay))
        raw = source.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        expected = item.get("sha256")
        proof = overlay.with_suffix(overlay.suffix + ".sha256")
        if not expected and source == overlay and proof.is_file():
            expected = proof.read_text().strip()
        if expected and digest != expected:
            raise OSError("Canvas checksum differs from annotation index")
        # Canvas inputs stay read-only. No missing cache file is created next to an annotation.
        with Image.open(io.BytesIO(raw)) as im:
            return resize_rgb(np.asarray(im.convert("RGB")))

    def close(self):
        self.pool.shutdown(wait=True)
        for name in ("numeric", "dojo_numeric", "dojo_layout", "canvas"):
            method = getattr(self, name)
            if hasattr(method, "cache_clear"):
                method.cache_clear()
        self.image_groups.clear()

    def episode_batch(self, job, images):
        i, wanted = job
        e = self.episodes[i]
        states, actions = self.numeric(i)
        frames = {row[1] for row in wanted}
        views = {}
        if images:
            if self.platform in ("libero", "robotwin"):
                import h5py

                with h5py.File(e["file"], "r") as h:
                    if self.platform == "libero":
                        obs = h[f"data/{e['episode']}/obs"]
                        views = {
                            key: {t: resize_rgb(np.asarray(obs[name][t])[::-1]) for t in frames}
                            for key, name in zip(
                                self.cameras, ("agentview_rgb", "eye_in_hand_rgb"), strict=True
                            )
                        }
                    else:
                        views = {
                            key: {
                                t: resize_rgb(bytes(h[f"observation/{name}/rgb"][t]))
                                for t in frames
                            }
                            for key, name in zip(
                                self.cameras,
                                ("head_camera", "left_camera", "right_camera"),
                                strict=True,
                            )
                        }
            elif self.platform == "robodojo":
                base = self.dojo_numeric(e["file"])[0]
                layout = self.dojo_layout(e["file"])
                rows = {}
                for t in frames:
                    row = e["offset"] - base + t
                    group = bisect_right(layout, row) - 1
                    raw = self.dojo_image_group(e["file"], group)[row - layout[group]].as_py()[
                        "bytes"
                    ]
                    rows[t] = resize_rgb(raw)
                views = {"rgb": rows}
            else:
                views = {
                    key: video_frames(path, frames, e["frames"])
                    for key, path in e["videos"].items()
                }
        output = []
        for pos, frame, prompt, stage, end in wanted:
            state = states[frame].copy()
            times = np.minimum(frame + e["shift"] + np.arange(self.horizon), end - 1)
            chunk = actions[times].copy()
            if self.platform in ("robotwin", "robodojo"):
                chunk[:, JOINTS] -= state[JOINTS]
            elif self.spec.get("delta_joints"):
                cols = self.spec["delta_joints"]
                chunk[:, cols] -= state[cols]
            item = dict(state=state, actions=chunk, prompt=prompt)
            item.update({key: view[frame] for key, view in views.items()})
            if self.spec["condition"] in ("task_canvas", "task"):
                item["prompt"] = self.conditions[stage]["task_instruction"]
            if self.spec["condition"] == "task_canvas":
                if images:
                    item["canvas"] = self.canvas(stage)
            output.append((pos, item))
        return output

    def fetch(self, ids, include_images=True):
        groups = defaultdict(list)
        for pos, value in enumerate(ids):
            i, frame, prompt, stage, end = self.locate(value)
            groups[i].append((pos, frame, prompt, stage, end))
        rows = [None] * len(ids)
        for result in self.pool.map(
            lambda job: self.episode_batch(job, include_images), groups.items()
        ):
            for pos, item in result:
                rows[pos] = item
        return {key: np.stack([r[key] for r in rows]) for key in rows[0]}
