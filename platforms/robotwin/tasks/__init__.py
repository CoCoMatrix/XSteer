"""Lazy registration keeps suite construction independent of SAPIEN."""

from .catalog import TASKS
from .composition_catalog import COMPOSITIONS
from .motion_catalog import IMPLEMENTED, MOTION
from .pair_catalog import ORDER_REBIND, REBIND, SPATIAL


def solve(adapter, entry):
    """Execute real robot primitives and physics; never teleport a solved state."""
    import mplib
    from envs.robot.planner import build_oracle_planners

    with adapter.runtime():
        mplib.set_global_seed(adapter.seed)
        build_oracle_planners(adapter.env.robot, adapter.env.scene)
        if hasattr(adapter.env, "configure_oracle"):
            adapter.env.configure_oracle()
        adapter.env.need_plan = True
        adapter.env.play_once()
    paired = hasattr(adapter.env, "conditions")
    for step in range(1250 if paired else 500):
        adapter.env.scene.step()
        if paired and step >= 499 and adapter.env.evidence.result()["success"]:
            break
    if not adapter.env.plan_success:
        raise RuntimeError("scripted oracle planning failed")
    if not adapter.env.evidence.result()["success"]:
        import json

        print(
            json.dumps(
                dict(
                    event="oracle_final_failure",
                    entry_id=entry.entry_id,
                    result=adapter.env.evidence.result(),
                    objects={
                        k: v.tolist() for k, v in adapter.privileged_state().object_pose.items()
                    },
                )
            ),
            flush=True,
        )


SOLVERS = {"Semantic_" + row[3]: solve for row in TASKS}


SOLVERS.update({"Spatial_" + row[1]: solve for row in SPATIAL})

SOLVERS.update({"Rebind_" + row[0]: solve for row in REBIND})

SOLVERS.update({"Rebind_" + row[1]: solve for row in ORDER_REBIND})

SOLVERS.update({"Motion_" + row[1]: solve for row in MOTION if row[0] in IMPLEMENTED})


SOLVERS.update({"Composition_" + name: solve for _, name, _, _ in COMPOSITIONS})
