"""Score RoboLab conditions with RoboLab's own predicates and log when each step first holds."""

from __future__ import annotations

from ..spec import Condition, Step


def holds(env, step: Step) -> bool:
    from robolab.core.task import conditionals as C

    o, t = step.obj, step.target
    kw = {"require_gripper_detached": True, "gripper_name": "gripper"}
    if step.kind == "in":
        r = C.object_in_container(env, object=o, container=t, require_contact_with=True, **kw)
    elif step.kind == "on":
        r = C.object_on_top(env, object=o, reference_object=t, **kw)
    elif step.kind in ("left", "right", "front", "behind"):
        fn = {
            "left": C.object_left_of,
            "right": C.object_right_of,
            "front": C.object_in_front_of,
            "behind": C.object_behind,
        }[step.kind]
        r = fn(env, object=o, reference_object=t, require_contact_with="table", **kw)
    elif step.kind == "out":
        r = C.object_outside_of_and_on_surface(env, object=o, container=t, surface="table", **kw)
    else:
        raise ValueError(f"unknown step kind {step.kind}")
    return bool(r.reshape(-1)[0].item()) if hasattr(r, "reshape") else bool(r)


class Monitor:
    """Control-step clock plus the first step at which each watched goal held."""

    def __init__(self, env):
        self.env = env
        self.t = 0
        self.first: dict[str, int] = {}
        self.watch: list[Step] = []

    def reset(self, watch: list[Step]) -> None:
        self.t, self.first, self.watch = 0, {}, list(watch)
        self.update(tick=False)

    def update(self, tick: bool = True) -> None:
        if tick:
            self.t += 1
        for step in self.watch:
            if step.key not in self.first and holds(self.env, step):
                self.first[step.key] = self.t

    def rubric(self, cond: Condition) -> dict[str, bool]:
        out = {}
        now = {s.key: holds(self.env, s) for s in cond.steps}
        for s in cond.steps:
            if now[s.key] and s.key not in self.first:
                self.first[s.key] = self.t
            out[s.key] = now[s.key]
        for s in cond.forbid:
            out[f"not {s.key}"] = not holds(self.env, s)
        if cond.ordered:
            times = [self.first.get(s.key) for s in cond.steps]
            out["order"] = all(t is not None for t in times) and all(
                a < b for a, b in zip(times, times[1:], strict=False)
            )
        return out

    def get(self) -> dict:
        return {"t": self.t, "first": dict(self.first)}

    def set(self, state: dict) -> None:
        self.t, self.first = state["t"], dict(state["first"])
