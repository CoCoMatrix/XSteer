"""Success predicates, keyed by SuiteEntry.success_predicate (see platforms/_template/)."""

from __future__ import annotations

from collections.abc import Callable

from xsteer.platform import PrivilegedState
from xsteer.schema.suite import SuiteEntry

PREDICATES: dict[str, Callable[[PrivilegedState, SuiteEntry], bool]] = {}


def _category_complete(category):
    def predicate(state, entry):
        result = state.extras.get("task_success", {}).get("rubric", {})
        return bool(
            result.get("order_valid", False)
            and result.get("category_complete", {}).get(category, False)
        )

    return predicate


for _category in ("pen", "action_camera", "toy_car"):
    PREDICATES[f"classify_objects_semantic_{_category}"] = _category_complete(_category)

for _category in ("pen", "oil_pen"):
    PREDICATES[f"fill_pen_holder_semantic_{_category}"] = _category_complete(_category)


def _task_flag(flag):
    def predicate(state, entry):
        return bool(state.extras.get("task_success", {}).get("rubric", {}).get(flag, False))

    return predicate


PREDICATES["fill_pen_holder_semantic_holder_picked_up"] = _task_flag("holder_picked_up")
PREDICATES["fill_pen_holder_semantic_complete"] = _task_flag("success")
PREDICATES["hang_mugs_semantic_complete"] = _task_flag("success")


def _mug_complete(role):
    def predicate(state, entry):
        rubric = state.extras.get("task_success", {}).get("rubric", {})
        return bool(rubric.get("order_valid") and rubric.get("role_complete", {}).get(role))

    return predicate


for _role in ("pumpkin", "brown", "other"):
    PREDICATES[f"hang_mugs_semantic_{_role}"] = _mug_complete(_role)


def _table_item_complete(item):
    def predicate(state, entry):
        rubric = state.extras.get("task_success", {}).get("rubric", {})
        return bool(rubric.get("order_valid") and rubric.get("item_complete", {}).get(item))

    return predicate


for _item in ("alarm", "garage", "mouse", "keyboard"):
    PREDICATES[f"organize_table_semantic_{_item}"] = _table_item_complete(_item)
PREDICATES["organize_table_semantic_complete"] = _task_flag("success")

PREDICATES["deposit_coin_semantic_complete"] = _task_flag("success")


def native_deposit_coin(state: PrivilegedState, entry: SuiteEntry) -> bool:
    """Reference-plan completion from the task's unchanged native reward latch."""
    return bool(state.extras.get("task_success", {}).get("success", False))


PREDICATES["native_deposit_coin"] = native_deposit_coin


def motion_task_complete(state: PrivilegedState, entry: SuiteEntry) -> bool:
    """Use the task's native success (including bottle first-grasp evidence)."""
    return bool(state.extras.get("task_success", {}).get("success", False))


PREDICATES["motion_task_complete"] = motion_task_complete


def _chain_step(name):
    """A Composition chain step has held (first time) and no earlier step came later."""

    def predicate(state, entry):
        rubric = state.extras.get("task_success", {}).get("rubric", {})
        return name in rubric.get("done_tick", {}) and not rubric.get("order_violations")

    return predicate


for _step in ("poured", "binned", "on_drawer", "fastened"):
    PREDICATES[f"composition_{_step}"] = _chain_step(_step)
PREDICATES["composition_complete"] = motion_task_complete


def _spatial_prefix(count):
    """The first `count` items of the required side order are done, in that order."""

    def predicate(state, entry):
        rubric = state.extras.get("task_success", {}).get("rubric", {})
        prefix = rubric.get("required_order", [])[:count]
        ticks = rubric.get("done_tick", {})
        if len(prefix) < count or any(label not in ticks for label in prefix):
            return False
        return all(ticks[a] < ticks[b] for a, b in zip(prefix, prefix[1:], strict=False))

    return predicate


for _count in range(1, 9):
    PREDICATES[f"spatial_first_{_count}_in_order"] = _spatial_prefix(_count)
PREDICATES["spatial_complete"] = _task_flag("success")


# --- Rebind ---------------------------------------------------------------------------
def _rebind_milestone(name):
    def predicate(state, entry):
        rubric = state.extras.get("task_success", {}).get("rubric", {})
        return name in rubric.get("milestones", ())

    return predicate


def _rebind_pair(key):
    def predicate(state, entry):
        rubric = state.extras.get("task_success", {}).get("rubric", {})
        return bool(rubric.get("pairs_by_color", {}).get(key))

    return predicate


def _register_rebind():
    from platforms.robodojo.tasks import _rebind_catalog as c

    milestones = {
        "cover_blocks_rebind": [f"uncovered:{x}" for x in c.COVER_COLORS],
        "play_Xylophone_rebind": [f"hit:{k}" for k in c.XYLO_KEYS],
        "make_toast_rebind": list(c.TOAST_TRAINED),
        "store_laptop_and_headphones_rebind": list(c.STORE_TRAINED),
    }
    for task, names in milestones.items():
        for name in names:
            key = name.replace(":", "_").replace(">=", "_ge_")
            PREDICATES[f"{task}_{key}"] = _rebind_milestone(name)
        PREDICATES[f"{task}_complete"] = _task_flag("success")
    for pairing in c.SCREW_PAIRINGS.values():
        for a, b in pairing:
            PREDICATES[f"fasten_screws_rebind_{a}_{b}"] = _rebind_pair(f"{a}_{b}")
    PREDICATES["fasten_screws_rebind_complete"] = _task_flag("success")


_register_rebind()
