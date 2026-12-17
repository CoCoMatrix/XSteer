"""Synthetic geometry/scoring tests; these do not prove robot feasibility."""

import numpy as np
import pytest

pytest.importorskip("dexjoco")
pytest.importorskip("mujoco")

import mujoco

from platforms.dexjoco.geometry import visual_center
from platforms.dexjoco.snapshot import capture, restore
from platforms.dexjoco.tasks.glasses_containers import GlassesContainersEnv


def move_visual_center(env, target):
    joint = env.data.jnt("glass_root").qpos
    centre = visual_center(env.model, env.data.geom_xpos, env.data.geom_xmat, env.glass_body_id)
    joint[:3] += target - centre
    mujoco.mj_forward(env.model, env.data)


def test_bucket_full_geometry_and_counterfactual_restore():
    env = GlassesContainersEnv(condition="B", render_mode="none")
    try:
        env.reset(seed=0)
        for name, value in [("glass_joint_0", 1.38), ("glass_joint_1", 1.29)]:
            env.data.jnt(name).qpos[:] = value
        rotation = env.data.xmat[env.bucket_body_id].reshape(3, 3)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        env.data.jnt("glass_root").qpos[3:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(env.model, env.data)
        target = env.data.xpos[env.bucket_body_id] + [0, 0, -0.04]
        move_visual_center(env, target)
        assert env.bucket_contains()
        fact = env.container_facts()
        assert fact["contains"] == [False, True]
        assert fact["released"] and fact["stable"]
        env.container_history = [fact] * 50
        assert env.rescore_history()["is_success"]
        state = capture(env, env.rescore_history())
        env.condition = "A"
        env.reset(seed=4)
        _, info = restore(env, state)
        assert not info["is_success"]
        # The visual center remains inside the reference volume, while the
        # entire geometry crosses the sloped side wall and must be rejected.
        move_visual_center(env, target + rotation[:, 0] * 0.13)
        corners = env.data.site_xpos[[env.model.site(f"bucket_ref_{i}").id for i in range(8)]]
        centre = visual_center(env.model, env.data.geom_xpos, env.data.geom_xmat, env.glass_body_id)
        assert np.all(centre >= corners.min(axis=0)) and np.all(centre <= corners.max(axis=0))
        assert not env.bucket_contains()
        move_visual_center(env, target + [0, 0, 0.25])
        assert not env.bucket_contains()
    finally:
        env.close()


def test_stationary_containers_and_folded_requirement():
    env = GlassesContainersEnv(condition="A", render_mode="none")
    try:
        env.reset(seed=0)
        fact = env.container_facts()
        fact.update(contains=[True, False], released=True, stable=True, fold_angles=[0.5, 1.2])
        env.container_history = [fact] * 50
        assert not env.rescore_history()["is_success"]
        fact["fold_angles"] = [1.2, 1.2]
        assert env.rescore_history()["is_success"]
        fact["containers_in_place"] = False
        assert not env.rescore_history()["is_success"]
    finally:
        env.close()
