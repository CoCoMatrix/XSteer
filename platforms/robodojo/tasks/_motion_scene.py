"""Task-local scene additions for Motion variants; native assets stay read-only.

Each evaluation seed is a pinned layout file (see _seed_layouts). Height
variants change only selected saved z coordinates; all other fields are copied.
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from ._motion_geometry import overlaps_aabb, transform_points

LAYOUT_SHA256 = {
    "hang_mugs": "d257f31ef0597bcc47470ce8df823a120283257669426175f0ee8099a83cb601",
    "insert_key": "2e8349f7073e2f0c20c3bc2fff8bd3c3e0de0719e4460e62cf39d2d6f69544c9",
    "plug_in_charger": "0fb33f8293090054014dc47c943d6388aa529acd2f2d4a5e2499834515012003",
    "put_bottles_into_dustbin": "3c2168f460d48dde2d72d55429f1af7e850725b642dfcb8c8d5e31ed2ec25537",
    "sort_nesting_dolls_by_size": (
        "a01c86062db05ce741bf9153c5c31ab57b85ee3b3dce9ad7c1be660eec00dfc1"
    ),
    "stack_bowls": "8ec7c160815f8955b5dd1af1a042673140cc2b6ac4b7536ee7fa9057e8a978f5",
    "push_T": "5d6c4c37b2715479cb6a16f6d1200c5de740f1fbbaa216640b3b8828295f0b07",
}


def anchored_xy(xy, reference, current):
    """Move an obstacle with its anchor objects, keeping its seed-0 relation to them.

    One anchor: same offset from it. Two anchors (start, goal): same fraction along
    start->goal and same perpendicular offset in metres. Unchanged anchors give xy.
    """
    xy, reference, current = (np.asarray(v, dtype=float) for v in (xy, reference, current))
    if np.array_equal(reference, current):
        return tuple(xy)
    if len(reference) == 1:
        return tuple(current[0] + xy - reference[0])
    (a0, b0), (a1, b1) = reference, current
    u0, u1 = (b0 - a0) / np.linalg.norm(b0 - a0), (b1 - a1) / np.linalg.norm(b1 - a1)
    n0, n1 = np.array([-u0[1], u0[0]]), np.array([-u1[1], u1[0]])
    t = (xy - a0) @ (b0 - a0) / ((b0 - a0) @ (b0 - a0))
    return tuple(a1 + t * (b1 - a1) + ((xy - a0) @ n0) * n1)


def slide_clear(xy, line, size, table_height, world_boxes, max_shift, step=0.005):
    """First centre at 0, +step, -step, +2 step, ... along `line` whose box clears every object.

    Seed-0 placements already clear, so they are returned unchanged. If nothing within
    max_shift clears, the unshifted centre is returned and the usual overlap check fails.
    """
    u = np.asarray(line, dtype=float) / np.linalg.norm(line)
    half = np.asarray(size, dtype=float) / 2
    for k in range(int(round(max_shift / step)) * 2 + 1):
        c = np.asarray(xy, dtype=float) + u * step * ((k + 1) // 2) * (1 if k % 2 else -1)
        centre = np.array([*c, table_height + half[2]])
        if not any(
            overlaps_aabb(centre - half, centre + half, lo, hi, tolerance=0.001)
            for lo, hi in world_boxes.values()
        ):
            return tuple(c)
    return tuple(xy)


def layout_xy(path, labels):
    """Saved planar positions of labelled objects in a layout file."""
    layout = json.loads(Path(path).read_text())
    found = {
        r["label"]: r["default_pos"][:2]
        for kind in ("Rigid", "Geometry")
        for records in layout.get(kind, {}).values()
        for r in records
    }
    return [found[label] for label in labels]


def positive_metres(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number in metres")
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number in metres")
    return float(value)


def raised_layout(layout, labels, height):
    """Return a copy with exactly the requested Rigid.default_pos.z edits."""
    result = deepcopy(layout)
    remaining = set(labels)
    for records in result.get("Rigid", {}).values():
        for record in records:
            if record.get("label") in remaining:
                record["default_pos"][2] += height
                remaining.remove(record["label"])
    if remaining:
        raise ValueError(f"Unknown pedestal labels: {sorted(remaining)}")
    return result


@dataclass(frozen=True)
class AddedBox:
    name: str
    center: tuple
    dimensions: tuple
    role: str = "obstacle"

    def __post_init__(self):
        if len(self.center) != 3 or not np.isfinite(self.center).all():
            raise ValueError("Box center must be finite xyz")
        if len(self.dimensions) != 3:
            raise ValueError("Box dimensions must have length three")
        for x in self.dimensions:
            positive_metres(x, "box dimension")

    def bounds(self):
        c, d = np.asarray(self.center), np.asarray(self.dimensions)
        return c - d / 2, c + d / 2


def author_box(stage, root, box):
    from pxr import Gf, UsdGeom, UsdPhysics

    cube = UsdGeom.Cube.Define(stage, f"{root}/xsteer_motion/{box.name}")
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr([Gf.Vec3f(-0.5), Gf.Vec3f(0.5)])
    xf = UsdGeom.Xformable(cube)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*box.center))
    xf.AddScaleOp().Set(Gf.Vec3d(*box.dimensions))
    color = (0.30, 0.38, 0.48) if box.role == "pedestal" else (0.85, 0.22, 0.08)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
    return cube.GetPrim()


class MotionSceneMixin:
    """Inherit the official task, layout, physics, reward, and action budget."""

    rebuild_on_reset = True
    raised_labels = ()
    pedestal_height = 0.0
    obstacle_xy = None  # seed-0 obstacle centre
    obstacle_anchors = ()  # labels the obstacle keeps its seed-0 relation to

    obstacle_slide_m = 0.0  # max slide along the anchor line to clear initial objects

    def obstacle_center_xy(self, positions, world_boxes, table_height):
        if not self.obstacle_anchors:
            return self.obstacle_xy
        from ._seed_layouts import seed_layouts

        reference = layout_xy(seed_layouts(self.xsteer_task_name)[0], self.obstacle_anchors)
        current = [positions[label] for label in self.obstacle_anchors]
        xy = anchored_xy(self.obstacle_xy, reference, current)
        if not self.obstacle_slide_m:
            return xy
        line = np.subtract(xy, current[0]) if len(current) == 1 else np.subtract(*current[::-1])
        size = (self.obstacle_length, self.obstacle_width, self.obstacle_height)
        return slide_clear(xy, line, size, table_height, world_boxes, self.obstacle_slide_m)

    def configure_evaluation(self):
        from env.seed_manager.seed_manager import SeedManager

        from ._seed_layouts import install_seed_layouts, seed_layouts

        if self.eval_seed != 0 or self.num_envs != 1:
            raise ValueError("Motion candidates validate one environment at layout_set 0")
        config = deepcopy(self.eval_cfg)
        config["task_name"] = self.mother_task
        labels, height = self.raised_labels, self.pedestal_height

        class MotionSeeds(SeedManager):
            def get_seed_scene_info(manager, seed):
                return raised_layout(super().get_seed_scene_info(seed), labels, height)

        manager = MotionSeeds(config)
        manager.init_eval()
        paths = seed_layouts(self.xsteer_task_name)
        if sha256(paths[0].read_bytes()).hexdigest() != LAYOUT_SHA256[self.mother_task]:
            raise ValueError(f"Official {self.mother_task} layout 0 changed")
        install_seed_layouts(manager, paths)
        self.seed_manager = manager

    def _install_motion_geometry(self):
        sm, lm = self.scene_manager, self.scene_manager.layout_manager
        self.motion_boxes = []
        for index, root in enumerate(sm.env_roots):
            table = lm.table_info[index]
            records = [
                r for typ in ("Rigid", "Geometry") for r in lm.get_layout_records(index, typ)
            ]
            world_boxes = {}
            positions = {r["label"]: r["default_pos"][:2] for r in records}
            for r in records:
                meta = lm.get_instance_metadata(index, label=r["label"])
                vertices = meta["geometry"]["aligned_bbox"]["vertices"]
                p = transform_points(vertices, r)
                world_boxes[r["label"]] = (p.min(0), p.max(0))
            for label in self.raised_labels:
                lo, hi = world_boxes[label]
                box = AddedBox(
                    f"pedestal_{label}",
                    (*((lo[:2] + hi[:2]) / 2), table["height"] + self.pedestal_height / 2),
                    (*(hi[:2] - lo[:2] + 0.012), self.pedestal_height),
                    "pedestal",
                )
                self.motion_boxes.append(box)
            if self.obstacle_xy is not None:
                self.motion_boxes.append(
                    AddedBox(
                        "obstacle",
                        (
                            *self.obstacle_center_xy(positions, world_boxes, table["height"]),
                            table["height"] + self.obstacle_height / 2,
                        ),
                        (self.obstacle_length, self.obstacle_width, self.obstacle_height),
                    )
                )
            for box in self.motion_boxes:
                lo, hi = box.bounds()
                xy, rect = np.asarray(table["pos"][:2]), np.asarray(table["size"])
                if np.any(lo[:2] < xy + rect[:2]) or np.any(hi[:2] > xy + rect[2:]):
                    raise ValueError(f"Added geometry outside native table: {box.name}")
                for label, (obj_lo, obj_hi) in world_boxes.items():
                    # Native metadata rounds to 0.1 mm; a support face may touch.
                    if overlaps_aabb(lo, hi, obj_lo, obj_hi, tolerance=0.001):
                        raise ValueError(f"{box.name} overlaps initial {label}")
                author_box(sm.stage, root, box)

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self._install_motion_geometry()

    def reset(self, seed=None, options=None):
        from ._seed_layouts import require_seed

        require_seed(self, seed)
        super().reset(seed=seed, options=options)
        self._install_motion_geometry()

    def run_reward(self):
        from utils.transformer import safe_deepcopy_keep_callable

        super().run_reward()
        self._motion_native_checks = safe_deepcopy_keep_callable(self.reward_manager.check_list[0])

    def get_task_state(self):
        # Motion scoring is the mother's own reward state, which the snapshot restores by
        # re-running run_reward; tasks with extra history (put_bottles) override this.
        return {"version": 1}

    def set_task_state(self, state):
        if state["version"] != 1:
            raise ValueError("Unsupported motion task snapshot")

    def get_task_success(self):
        from utils.transformer import safe_deepcopy_keep_callable

        rm = self.reward_manager
        checks = getattr(self, "_motion_native_checks", rm.check_list[0])
        rubric = {
            f"native:{g}:{i}": bool(rm.check_once(safe_deepcopy_keep_callable(check), 0))
            for g, group in enumerate(checks)
            for i, check in enumerate(group)
        }
        return {"success": bool(rm.get_reward()[0] > 1 - 1e-3), "rubric": rubric}

    def gen_instruction(self, env_idx):
        return [self.motion_prompt]

    def gen_detailed_instruction(self, env_idx):
        original = super().gen_detailed_instruction(env_idx)
        if self.obstacle_xy is not None:
            return original + "\n\nComplete the task while avoiding the added fixed obstacle."
        return original
