"""Resample placement within one official kitchen without reselecting its assets."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np


def samplers(root):
    yield root
    children = getattr(root, "samplers", ())
    for child in children.values() if isinstance(children, dict) else children:
        yield from samplers(child)


def reset_layout(env, seed):
    original_setup = env._setup_scene
    placement_rng, base_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
    ]
    with ExitStack() as context:

        def setup():
            # Native fixture articulation and task parameters use the original RNG.
            original_setup()
            with ExitStack() as sampling:
                for sampler in samplers(env.placement_initializer):
                    sampling.enter_context(patch.object(sampler, "rng", placement_rng))
                env.object_placements = env.placement_initializer.sample(
                    placed_objects=env.fxtr_placements
                )
            context.enter_context(patch.object(env, "rng", base_rng))

        context.enter_context(patch.object(env, "_setup_scene", setup))
        return env.reset()


@contextmanager
def seeded_kitchen_build(scene_seed):
    # The upstream counter builder draws collision-geom RGBA from legacy numpy.random.
    state = np.random.get_state()
    try:
        np.random.seed(scene_seed)
        yield
    finally:
        np.random.set_state(state)


def restore_initial_observation(env, observation, proof_path, scene_seed, layout_seed):
    """Reuse the camera capture from this physical reset across history conditions."""
    import hashlib
    import json
    from pathlib import Path

    path = Path(proof_path)
    proof = json.loads(path.read_text())
    reference = proof["B"]

    def digest(array):
        return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

    if (proof["task"], proof["seed"], proof["layout_seed"]) != (
        type(env).__name__,
        scene_seed,
        layout_seed,
    ):
        raise ValueError("Frozen B identity mismatch")
    if digest(env.sim.get_state().flatten().astype("<f8")) != reference["physical"]:
        raise ValueError("Frozen B physics mismatch")
    if observation["instruction"] != reference["instruction"]:
        raise ValueError("Frozen B instruction mismatch")
    for key, expected in reference["robot"].items():
        if digest(observation[key]) != expected:
            raise ValueError(f"Frozen B sensor mismatch: {key}")
    camera_file = path.with_name(path.stem + "-B-cameras.npz")
    with np.load(camera_file, allow_pickle=False) as images:
        for key, expected in reference["cameras"].items():
            image, live = images[key], observation[key]
            if digest(image) != expected or image.dtype != live.dtype or image.shape != live.shape:
                raise ValueError(f"Frozen B image mismatch: {key}")
            delta = np.abs(image.astype(np.int16) - live)
            if delta.max() > 1 or np.count_nonzero(delta) > delta.size * 0.001:
                raise ValueError(f"Unmatched B render: {key}")
            observation[key] = image
    return observation
