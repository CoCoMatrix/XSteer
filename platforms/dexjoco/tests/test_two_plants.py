"""Native geometry and negative scoring checks, not robot execution evidence."""

import numpy as np
import pytest

pytest.importorskip("dexjoco")
pytest.importorskip("mujoco")

from dexjoco.envs.water_plant import WaterPlantEnv

from platforms.dexjoco.tasks.two_plants import TwoPlantsEnv


def test_same_scene_and_identical_plant_geometry():
    original = WaterPlantEnv(render_mode="none")
    env = TwoPlantsEnv(condition="A", render_mode="none")
    try:
        for kind, count in (
            ("body", original.model.nbody),
            ("geom", original.model.ngeom),
            ("site", original.model.nsite),
            ("joint", original.model.njnt),
            ("actuator", original.model.nu),
            ("sensor", original.model.nsensor),
        ):
            assert [getattr(original.model, kind)(i).name for i in range(count)] == [
                getattr(env.model, kind)(i).name for i in range(count)
            ]
        env.reset(seed=2)
        state = np.r_[env.data.qpos, env.model.body_pos.ravel(), env.model.body_quat.ravel()]
        left = env.selected_index
        env.condition = "B"
        env.reset(seed=2)
        assert left != env.selected_index
        np.testing.assert_array_equal(
            state, np.r_[env.data.qpos, env.model.body_pos.ravel(), env.model.body_quat.ravel()]
        )
        centres = env.data.xpos[env.plant_ids]
        assert np.linalg.norm(centres[0, :2] - centres[1, :2]) > 0.4
        first, second = (
            np.flatnonzero(env.model.geom_bodyid == body_id) for body_id in env.plant_ids
        )
        for field in (
            "geom_type",
            "geom_size",
            "geom_pos",
            "geom_quat",
            "geom_dataid",
            "geom_matid",
            "geom_contype",
            "geom_conaffinity",
            "geom_friction",
        ):
            values = getattr(env.model, field)
            np.testing.assert_array_equal(values[first], values[second])
    finally:
        original.close()
        env.close()


def test_wrong_plant_activation_remains_a_failure():
    env = TwoPlantsEnv(condition="A", render_mode="none")
    try:
        env.reset(seed=0)
        target = [False, False]
        target[env.selected_index] = True
        other = [not value for value in target]
        env.spray_history = [{"trigger": 0.4, "hits": target}] * 30
        assert env.rescore_history()["is_success"]
        env.condition = "B"
        assert not env.rescore_history()["is_success"]
        env.condition = "A"
        env.spray_history.insert(0, {"trigger": 0.4, "hits": other})
        result = env.rescore_history()
        assert result["off_target_failure"] and not result["is_success"]
    finally:
        env.close()
