import numpy as np


# Copied from simpleicl/data/convert_robotwin_to_lerobot.py (ee1e184) to avoid its av/h5py imports.
def _build_dataset_stats_from_episode_stats(episode_stats: list[dict]) -> dict:
    """Aggregate scalar episode stats without retaining all transitions in RAM."""

    def field(category: str) -> dict:
        values = [item[category] for item in episode_stats]
        counts = np.asarray([item["count"][0] for item in values], dtype=np.float64)
        total = counts.sum()
        means = np.asarray([item["mean"] for item in values], dtype=np.float64)
        stds = np.asarray([item["std"] for item in values], dtype=np.float64)
        mean = (means * counts[:, None]).sum(axis=0) / total
        variance = ((stds**2 + (means - mean) ** 2) * counts[:, None]).sum(axis=0) / total
        minimum = np.min(np.asarray([item["min"] for item in values], dtype=np.float64), axis=0)
        maximum = np.max(np.asarray([item["max"] for item in values], dtype=np.float64), axis=0)
        q01 = np.min(
            np.asarray([item.get("q01", item["min"]) for item in values], dtype=np.float64),
            axis=0,
        )
        q99 = np.max(
            np.asarray([item.get("q99", item["max"]) for item in values], dtype=np.float64),
            axis=0,
        )
        result = {
            "min": minimum.tolist(),
            "max": maximum.tolist(),
            "q01": q01.tolist(),
            "q99": q99.tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(np.maximum(variance, 0)).tolist(),
        }
        # Current SimpleICL configs use global_* with z-score normalization.
        return {
            f"{prefix}_{name}": value
            for prefix in ("stepwise", "global")
            for name, value in result.items()
        }

    return {
        "state": {"default": field("observation.state")},
        "action": {"default": field("action")},
        "num_episodes": len(episode_stats),
        "num_transition": int(sum(item["observation.state"]["count"][0] for item in episode_stats)),
    }
