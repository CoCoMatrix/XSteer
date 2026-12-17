"""External tasks discovered by RoboDojo's native loader after Isaac starts.

Keep imports lazy: suite building and CPU tests must not import Isaac modules.
Only the namespace search path is extended; upstream source files are untouched.
"""

from importlib import import_module
from pathlib import Path

TASKS = {
    "classify_objects_semantic": "classify_objects",
    "fill_pen_holder_semantic": "fill_pen_holder",
    "hang_mugs_semantic": "hang_mugs",
    "organize_table_semantic": "organize_table",
    "deposit_coin_semantic": "deposit_coin",
    "deposit_coin_motion": "deposit_coin",
    "hang_mugs_motion": "hang_mugs",
    "insert_key_motion": "insert_key",
    "plug_in_charger_motion": "plug_in_charger",
    "put_bottles_into_dustbin_motion": "put_bottles_into_dustbin",
    "sort_nesting_dolls_by_size_motion": "sort_nesting_dolls_by_size",
    "stack_bowls_motion": "stack_bowls",
    "push_T_motion": "push_T",
    "fill_pen_holder_spatial": "fill_pen_holder",
    "stack_bowls_spatial": "stack_bowls",
    "put_bottles_into_dustbin_spatial": "put_bottles_into_dustbin",
    "swap_T_spatial": "swap_T",
    "make_toast_spatial": "make_toast",
    "cover_blocks_rebind": "cover_blocks",
    "play_Xylophone_rebind": "play_Xylophone",
    "make_toast_rebind": "make_toast",
    "store_laptop_and_headphones_rebind": "store_laptop_and_headphones",
    "organize_table_rebind": "organize_table",
    "fasten_screws_rebind": "fasten_screws",
    "pour_liquid_then_dustbin_composition": "pour_liquid_into_cup",
    "pour_liquid_then_drawer_composition": "pour_liquid_into_cup",
    "pour_liquid_then_fasten_screw_composition": "pour_liquid_into_cup",
}


def register(task):
    if task not in TASKS:
        return
    package = import_module("task.RoboDojo.tasks")
    path = str(Path(__file__).parent)
    if path not in package.__path__:
        package.__path__.append(path)


def solve_classify_objects_semantic(adapter, entry):
    module = import_module("task.RoboDojo.tasks.classify_objects_semantic")
    module.solve(adapter, entry)


def solve_fill_pen_holder_semantic(adapter, entry):
    module = import_module("task.RoboDojo.tasks.fill_pen_holder_semantic")
    module.solve(adapter, entry)


def solve_hang_mugs_semantic(adapter, entry):
    module = import_module("task.RoboDojo.tasks.hang_mugs_semantic")
    module.solve(adapter, entry)


def solve_organize_table_semantic(adapter, entry):
    module = import_module("task.RoboDojo.tasks.organize_table_semantic")
    module.solve(adapter, entry)


def solve_deposit_coin_semantic(adapter, entry):
    module = import_module("task.RoboDojo.tasks.deposit_coin_semantic")
    module.solve(adapter, entry)


def solve_deposit_coin_motion(adapter, entry):
    module = import_module("task.RoboDojo.tasks.deposit_coin_motion")
    return module.solve(adapter, entry)


def _lazy_solver(task):
    def solve(adapter, entry):
        import_module(f"task.RoboDojo.tasks.{task}").solve(adapter, entry)

    return solve


SOLVERS = {
    "classify_objects_semantic": solve_classify_objects_semantic,
    "fill_pen_holder_semantic": solve_fill_pen_holder_semantic,
    "hang_mugs_semantic": solve_hang_mugs_semantic,
    "organize_table_semantic": solve_organize_table_semantic,
    "deposit_coin_semantic": solve_deposit_coin_semantic,
    "deposit_coin_motion": solve_deposit_coin_motion,
    "cover_blocks_rebind": _lazy_solver("cover_blocks_rebind"),
    "play_Xylophone_rebind": _lazy_solver("play_Xylophone_rebind"),
    "make_toast_rebind": _lazy_solver("make_toast_rebind"),
    "store_laptop_and_headphones_rebind": _lazy_solver("store_laptop_and_headphones_rebind"),
    "organize_table_rebind": _lazy_solver("organize_table_rebind"),
    "fasten_screws_rebind": _lazy_solver("fasten_screws_rebind"),
}


def _motion_solver(task):
    def solve(adapter, entry):
        return import_module(f"task.RoboDojo.tasks.{task}").solve(adapter, entry)

    return solve


for _task in (
    "hang_mugs_motion",
    "insert_key_motion",
    "plug_in_charger_motion",
    "put_bottles_into_dustbin_motion",
    "sort_nesting_dolls_by_size_motion",
    "stack_bowls_motion",
    "push_T_motion",
):
    SOLVERS[_task] = _motion_solver(_task)

# Spatial tasks share the same lazy pattern: import the task module only inside Isaac.
SPATIAL_TASKS = (
    "fill_pen_holder_spatial",
    "stack_bowls_spatial",
    "put_bottles_into_dustbin_spatial",
    "swap_T_spatial",
    "make_toast_spatial",
)
for _task in SPATIAL_TASKS:
    SOLVERS[_task] = _motion_solver(_task)

COMPOSITION_TASKS = tuple(t for t in TASKS if t.endswith("_composition"))
for _task in COMPOSITION_TASKS:
    SOLVERS[_task] = _motion_solver(_task)
