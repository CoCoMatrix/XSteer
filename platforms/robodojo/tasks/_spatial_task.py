"""Isaac-side mixin: mother's native success + a left/right start-side factor check.

Subclass order: ``class x_spatial(SpatialOrderMixin, mother)``. The subclass
provides ``spatial_items()`` (labels whose initial x defines left/right) and
either ``item_done(label)`` (the mother's own per-item check; the factor is the
order in which items first satisfy it) or ``final_factor()`` (a check on the end
state, built from the mother's own reward functions). Nothing here adds
thresholds to the mother's success.
"""

from copy import deepcopy

import numpy as np

from platforms.robodojo.tasks._spatial_order import (
    FirstDoneHistory,
    side_order,
    validate_direction,
)

# Same short persistence window the semantic tasks use (0.12 s).
STABLE_SECONDS = 0.12


class SpatialOrderMixin:
    rebuild_on_reset = True

    def __init__(self, config, app, *, start_side="left", **kwargs):
        self.start_side = validate_direction(start_side)
        self.order_history = None
        self.initial_x = {}
        self._sampling = False
        super().__init__(config, app, **kwargs)
        if self.num_envs != 1:
            raise NotImplementedError("Spatial order tasks support one environment")

    # ------------------------------------------------------------ subclass API
    def spatial_items(self):
        raise NotImplementedError

    def item_done(self, label):
        raise NotImplementedError

    def required_order(self):
        return side_order(self.initial_x, self.start_side)

    # End-state factor tasks override this and leave item_done unimplemented.
    final_factor = None

    # ------------------------------------------------------------ layouts
    # Seed i is the pinned file listed under "seeds" in
    # env/layouts/<task>.sources.json (see _seed_layouts), never the enumeration
    # order of whatever upstream layouts happen to be installed.

    def spatial_class(self):
        # create_eval_env wraps the task class, so type(self) is not the task.
        return next(c for c in type(self).__mro__ if c.__name__.endswith("_spatial"))

    def mother_class(self):
        mro = type(self).__mro__
        return mro[mro.index(SpatialOrderMixin) + 1]

    def mother_name(self):
        return self.spatial_class().__name__.removesuffix("_spatial")

    def configure_evaluation(self):
        from platforms.robodojo.tasks._seed_layouts import install_seed_layouts, seed_layouts

        if self.eval_seed != 0:
            raise ValueError("Spatial tasks use official eval layout set 0 only")
        install_seed_layouts(self.seed_manager, seed_layouts(self.spatial_class().__name__))

    # ------------------------------------------------------------ helpers
    def pose(self, label):
        p, q = self.scene_manager.layout_manager.get_instance_pose(
            env_idx=0, label=label, relative=False
        )
        return np.array(p, dtype=float, copy=True), np.array(q, dtype=float, copy=True)

    def native_success(self):
        return bool(self.reward_manager.get_reward()[0] > 1 - 1e-3)

    # ------------------------------------------------------------ lifecycle
    def reset(self, seed=None, options=None):
        self._sampling = False
        self.order_history = None
        super().reset(seed=seed, options=options)

    def run_reward(self):
        super().run_reward()
        self.start_tracking()

    def start_tracking(self):
        items = self.spatial_items()
        self.initial_x = {k: float(self.pose(k)[0][0]) for k in items}
        self.order_history = FirstDoneHistory(items, int(np.ceil(STABLE_SECONDS / self.dt)))
        self._sampling = True

    def sim_step(self, render=True):
        super().sim_step(render=render)
        if self._sampling and self.final_factor is None:
            self.order_history.update(k for k in self.order_history.labels if self.item_done(k))

    # ------------------------------------------------------------ judging
    def spatial_result(self):
        if self.final_factor is None:
            now = [k for k in self.order_history.labels if self.item_done(k)]
            result = self.order_history.evaluate(self.required_order(), now)
        else:
            result = {"required_order": self.required_order(), **self.final_factor()}
        result["start_side"] = self.start_side
        result["initial_x"] = dict(self.initial_x)
        result["native_success"] = self.native_success()
        result["success"] = bool(result["native_success"] and result["order_ok"])
        return result

    def get_task_success(self):
        result = self.spatial_result()
        return {"success": result["success"], "rubric": result}

    def get_task_state(self):
        return {
            "version": 1,
            "initial_x": dict(self.initial_x),
            "history": self.order_history.snapshot(),
        }

    def set_task_state(self, state):
        if state["version"] != 1:
            raise ValueError("Unsupported spatial-order snapshot version")
        self.initial_x = dict(state["initial_x"])
        self.order_history.restore(deepcopy(state["history"]))


# ---------------------------------------------------------------- state-fixture helpers
# Explicit physical-state writes for solve() (tasks.md §2). They never touch the
# order history or the success latch; those only see what physics produces.


def instance_name(env, label):
    lm = env.scene_manager.layout_manager
    for kind in ("Rigid", "Geometry", "Articulation"):
        for record in lm.get_layout_records(0, kind):
            if record["label"] == label:
                return record["inst_name"]
    raise KeyError(label)


def bbox(env, label):
    lm = env.scene_manager.layout_manager
    return np.asarray(lm.get_instance_bbox_vertices(instance_name(env, label), 0), dtype=float)


def set_pose(env, label, position, orientation):
    import torch

    obj = env.scene_manager.layout_manager.get_scene_object(0, instance_name(env, label))
    obj.set_world_pose(
        position=np.asarray(position, dtype=float), orientation=np.asarray(orientation, dtype=float)
    )
    obj.set_linear_velocity(torch.zeros(3))
    obj.set_angular_velocity(torch.zeros(3))


def settle(adapter, steps):
    from platforms.robodojo.snapshot import refresh_cameras_after_state_change

    refresh_cameras_after_state_change(adapter)
    action = adapter.noop_action()
    for _ in range(steps):
        if adapter.env.end_flag[0]:
            break
        adapter.step(action)
    # Refresh again so review frames do not keep ghosts of teleported objects.
    refresh_cameras_after_state_change(adapter)


def require_success(adapter, entry, name):
    result = adapter.check_success(entry)
    if not result["success"]:
        raise RuntimeError(f"{name} fixture failed: {result['rubric']}")
