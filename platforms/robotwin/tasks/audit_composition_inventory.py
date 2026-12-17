"""Conservative task-owned asset capacity audit of the pinned native task definitions.

If three required subject classes cannot coexist even in an overapproximation of
load_actors, no ordering of those subjects can occur in that native task. This is
a template-level exclusion proof, not an audit of arbitrary externally supplied D0.
"""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path

REQUIRED = {
    "RT-COMP-001": ("047_mouse", "048_stapler", "077_phone"),
    "RT-COMP-002": ("021_cup", "056_switch", "002_bowl"),
    "RT-COMP-003": ("block", "050_bell", "047_mouse"),
    "RT-COMP-004": ("036_cabinet", "056_switch", "002_bowl"),
}
CREATORS = {"create_actor", "rand_create_actor", "rand_create_sapien_urdf_obj"}
BOXES = {"create_box", "create_visual_box"}
PURE = {
    "ArmTag",
    "ValueError",
    "abs",
    "deepcopy",
    "get_available_model_ids",
    "len",
    "list",
    "pow",
    "rand_pose",
    "range",
    "sapien.Pose",
    "sorted",
    "self.add_prohibit_area",
    "self.delay",
    "self.together_open_gripper",
}
METHODS = {"append", "items", "get_pose", "get_p", "set_mass", "tolist"}


def inventory(source):
    tree = ast.parse(source)
    load = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "load_actors"
    )
    parents = {child: parent for parent in ast.walk(load) for child in ast.iter_child_nodes(parent)}
    assignments = {}
    for node in ast.walk(load):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                assignments.setdefault(ast.unparse(target), []).append(node.value)

    def values(node, seen=frozenset()):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return {"block" if node.value == "086_woodenblock" else node.value}
        if isinstance(node, (ast.List, ast.Tuple)):
            return set().union(*(values(item, seen) for item in node.elts))
        if isinstance(node, ast.Subscript):
            return values(node.value, seen)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "np.random.choice":
            return values(node.args[0], seen)
        key = ast.unparse(node)
        if key in assignments and key not in seen:
            return set().union(*(values(v, seen | {key}) for v in assignments[key]))
        return {"*"}

    local_helpers = {n.name for n in ast.walk(load) if isinstance(n, ast.FunctionDef)}
    slots, unsupported = [], []
    load_nodes = set(ast.walk(load))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node not in load_nodes:
            name = ast.unparse(node.func)
            if name in CREATORS | BOXES:
                unsupported.append("actor creation outside load_actors: " + name)
    for node in ast.walk(load):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        if name not in CREATORS | BOXES:
            safe = (
                name in PURE | local_helpers
                or name.startswith("np.")
                or isinstance(node.func, ast.Attribute)
                and node.func.attr in METHODS
            )
            if not safe:
                unsupported.append(name)
            continue
        models = (
            {"block"}
            if name in BOXES
            else values(
                next((k.value for k in node.keywords if k.arg == "modelname"), ast.Constant(None))
            )
        )
        parent, repeated = parents.get(node), False
        while parent is not None and parent is not load:
            repeated |= isinstance(parent, (ast.For, ast.While, ast.FunctionDef))
            parent = parents.get(parent)
        # Three slots suffice to overapproximate any number of repeats for a
        # three-distinct-subject candidate. Branches are combined, never pruned.
        slots.extend([sorted(models)] * (3 if repeated else 1))
    if unsupported:
        slots.extend([["*"]] * 3)  # An unknown helper cannot establish exclusion.
    return dict(slots=slots, unsupported_calls=sorted(set(unsupported)))


def can_coexist(required, slots):
    if not required:
        return True
    return any(
        (required[0] in slot or "*" in slot)
        and can_coexist(required[1:], slots[:i] + slots[i + 1 :])
        for i, slot in enumerate(slots)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    split = json.loads((Path(__file__).parent / "manifests/train_split.json").read_text())
    tasks = {}
    for task in split["train_tasks"]:
        source = (args.upstream / "envs" / (task + ".py")).read_bytes()
        pinned = subprocess.check_output(
            [
                "git",
                "-C",
                str(args.upstream),
                "show",
                split["upstream_commit"] + ":envs/" + task + ".py",
            ]
        )
        row = inventory(source.decode())
        row["source_sha256"] = hashlib.sha256(source).hexdigest()
        row["matches_pinned_source"] = source == pinned
        row["excluded_candidates"] = [
            k for k, subjects in REQUIRED.items() if not can_coexist(subjects, row["slots"])
        ]
        tasks[task] = row
    report = dict(
        scope="Native load_actors task-owned assets only; all model selections and orders. "
        "Assumes the supplied native task definitions and asset constructors; does not certify "
        "external D0 modifications, clutter manipulation, or additional task generators.",
        required_subjects=REQUIRED,
        upstream_commit=split["upstream_commit"],
        tasks=tasks,
        passed=all(
            row["matches_pinned_source"] and len(row["excluded_candidates"]) == len(REQUIRED)
            for row in tasks.values()
        ),
        full_d0_verified=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(passed=report["passed"], tasks=len(tasks))))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
