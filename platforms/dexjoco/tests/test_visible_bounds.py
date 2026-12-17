"""Bounds must enclose the full transformed geometry, not just object origins."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from platforms.dexjoco.geometry import visual_bounds  # noqa: E402


def test_rotated_sphere_has_rotation_invariant_bounds():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body name="target" pos=".1 .2 .3" euler="30 40 50">
      <geom type="sphere" size=".02"/>
    </body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    low, high = visual_bounds(model, data.geom_xpos, data.geom_xmat, model.body("target").id)
    np.testing.assert_allclose(low, [0.08, 0.18, 0.28], atol=1e-12)
    np.testing.assert_allclose(high, [0.12, 0.22, 0.32], atol=1e-12)


def test_descendant_geometry_can_extend_outside_container_despite_inside_root():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body name="target">
      <geom type="box" size=".01 .01 .01"/>
      <body pos=".14 0 0"><geom type="box" size=".02 .01 .01"/></body>
    </body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    low, high = visual_bounds(model, data.geom_xpos, data.geom_xmat, model.body("target").id)
    assert abs(data.xpos[model.body("target").id, 0]) < 0.145
    assert high[0] > 0.145
    np.testing.assert_allclose(low, [-0.01, -0.01, -0.01])
    np.testing.assert_allclose(high, [0.16, 0.01, 0.01])
