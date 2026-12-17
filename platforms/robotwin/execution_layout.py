"""Private physical parameters and layout randomization for the frozen E tasks."""

from contextlib import contextmanager

import numpy as np

# These values are bound by each task before any layout RNG is sampled.
LATENT_FIELDS = {
    "MountedPeg": ("mount_offset", "shaft_length", "shaft_half", "aperture_half"),
    "LongShaftInsertion": ("mount_offset", "shaft_length", "shaft_half", "aperture_half"),
    "ToolGeometry": ("head_offset",),
    "HeightCup": ("height_delta",),
    "BimanualTray": ("handle_heights",),
    "EccentricPush": ("ballast",),
    "DynamicHandover": ("grip_friction",),
}


@contextmanager
def execution_layout(env, layout_seed):
    """Re-sample only the original actor-placement draws, leaving Natural untouched."""
    if layout_seed is None:
        yield
        return
    original = env.load_actors

    def load_actors():
        state = np.random.get_state()
        try:
            np.random.seed(layout_seed)
            return original()
        finally:
            np.random.set_state(state)

    env.load_actors = load_actors
    try:
        yield
    finally:
        env.load_actors = original
