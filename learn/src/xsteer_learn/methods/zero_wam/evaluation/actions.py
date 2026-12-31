"""Pack training quantiles into the original 30-channel head. Decode only once in VA_Server."""
import numpy as np

from .plan import check


def quantiles(stats, groups, slots):
    bounds = stats["norm_stats"]
    return pack(slots, {q: [x for group in groups for x in bounds["action." + group + ".position"][q]]
                        for q in ("q01", "q99")})


def pack(slots, bounds):
    check(len(set(slots)) == len(slots) and min(slots) >= 0 and max(slots) < 30, "Invalid slots")
    result = {}
    for name in ("q01", "q99"):
        values = np.asarray(bounds[name], dtype=np.float32)
        check(values.shape == (len(slots),) and np.isfinite(values).all(), "Invalid quantiles")
        array = np.zeros(30, dtype=np.float32)
        array[slots] = values
        result[name] = array.tolist()
    check(np.all(np.asarray(result["q01"]) <= result["q99"]), "Reversed quantiles")
    return result


def executable(values, spec, initial):
    steps = spec.ACTIONS_PER_FRAME
    array = np.asarray(values, dtype=np.float32)
    check(array.shape == (len(spec.SLOTS), spec.CHUNK, steps) and np.isfinite(array).all(),
          "Invalid action chunk")
    # Two-frame models reserve their first frame for the measured starting state.
    skip = int(initial and spec.CHUNK == 2)
    return array[:, skip:].transpose(1, 2, 0).reshape(-1, len(spec.SLOTS)).copy()
