"""Reference-plan predicates for the selected mug."""


def _target(entry):
    if "side" in entry.task_kwargs:
        return f"mug_{entry.task_kwargs['side']}"
    return "apple" if entry.task_kwargs["target"] == "apple" else "obj"


def grasped(state, entry):
    return _target(entry) in state.extras["grasped"]


def target_in_cabinet(state, entry):
    return _target(entry) in state.extras["in_cabinet"]


PREDICATES = {"grasped": grasped, "target_in_cabinet": target_in_cabinet}


def environment_success(state, entry):
    return bool(state.extras.get("environment_success", False))


PREDICATES["environment_success"] = environment_success
for _event in (
    "drawer_open",
    "drawer_closed",
    "cab_open",
    "cab_closed",
    "water_on",
    "water_off",
    "placed",
):
    PREDICATES["sequence_" + _event] = lambda state, entry, event=_event: (
        event in state.extras.get("sequence_events", [])
    )
