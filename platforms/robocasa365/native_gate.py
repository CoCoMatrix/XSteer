"""Private comparisons with the preregistered native scene, before the first model call."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np


def verify_origin(adapter, entry, seed, layout_seed, observation):
    proof_dir = Path(os.environ["XSTEER_ITERATE_PROOFS"])  # set by scripts/iterate.py
    proof = json.loads((proof_dir / f"{entry.task}-{seed}.json").read_text())
    target = proof["A" if layout_seed is None else "B"]
    if layout_seed is not None and layout_seed != proof["layout_seed"]:
        raise ValueError("incorrect native Reset layout seed")
    env = adapter.env
    meta = env.get_ep_meta()
    identity = hashlib.sha256(
        json.dumps(
            {
                k: v
                for k, v in meta.items()
                if k not in ("init_robot_base_pos", "init_robot_base_ori")
            },
            sort_keys=True,
            default=lambda v: np.asarray(v).tolist(),
        ).encode()
    ).hexdigest()
    physics = hashlib.sha256(env.sim.get_state().flatten().astype("<f8").tobytes()).hexdigest()
    if (
        meta["lang"] != target["instruction"]
        or physics != target["physical"]
        or env._check_success()
    ):
        raise ValueError(
            f"Native origin mismatch: {entry.task}/{seed}, "
            f"physical={physics == target['physical']}, "
            f"identity={identity == target['identity']}, "
            f"instruction={meta['lang'] == target['instruction']}"
        )
    if entry.task in ("CoffeeSetupMug", "PickPlaceCounterToCabinet"):
        # The target starts on an elevated work surface in these registered kitchens.
        pos = env.sim.data.body_xpos[env.obj_body_id["obj"]]
        if not np.allclose(pos, target["objects"]["obj"], rtol=0, atol=1e-8) or pos[2] < 0.65:
            raise ValueError(f"native target outside registered countertop start: {pos}")
    if identity != target["identity"]:
        # A legacy metadata serialization can vary between processes. Require independent
        # sensor, object and asset-appearance evidence before accepting that case.
        obs = adapter._policy_obs(observation)
        for key, expected in target["robot"].items():
            if hashlib.sha256(np.ascontiguousarray(obs[key]).tobytes()).hexdigest() != expected:
                raise ValueError(f"native robot sensor mismatch: {key}")
        for name, position in target["objects"].items():
            np.testing.assert_allclose(
                env.sim.data.body_xpos[env.obj_body_id[name]], position, rtol=0, atol=1e-8
            )
        for key, expected in target["cameras"].items():
            if hashlib.sha256(np.ascontiguousarray(obs[key]).tobytes()).hexdigest() == expected:
                continue
            if layout_seed is None:
                raise ValueError(f"native A image mismatch: {key}")
            with np.load(
                proof_dir / f"{entry.task}-{seed}-B-cameras.npz", allow_pickle=False
            ) as images:
                ref = images[key]
                assert hashlib.sha256(ref.tobytes()).hexdigest() == expected
                delta = np.abs(ref.astype(np.int16) - obs[key])
                if delta.max() > 1 or np.count_nonzero(delta) > delta.size * 0.001:
                    raise ValueError(f"native B image mismatch: {key}")
    return target["identity"]
