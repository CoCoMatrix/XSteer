"""Lossless model-side records; the simulator owns execution and score records."""

from pathlib import Path
from time import time_ns
from uuid import uuid4

import numpy as np


class ModelHistory:
    def __init__(self, root):
        self.root = Path(root)
        self.directory = None

    def reset(self, seed):
        self.directory = self.root / f"{seed}-{uuid4().hex}"
        self.directory.mkdir(parents=True, exist_ok=False)

    def write(self, obs, images, state, *, chunk=None, encoder_frame=None, model_inputs=None):
        step = int(obs["step"])
        record = dict(
            control_step=step,
            recorded_ns=time_ns(),
            instruction=obs["instruction"],
            robot_state=state,
            **{f"rgb_{k}": v for k, v in images.items()},
        )
        if model_inputs:
            record.update(model_inputs)
        if chunk is not None:
            record["predicted_chunk"] = chunk
        if encoder_frame is not None:
            record["encoder_frame"] = encoder_frame.detach().cpu().float().numpy()
        with (self.directory / f"{step:06}.npz").open("xb") as file:
            np.savez_compressed(file, **record)
