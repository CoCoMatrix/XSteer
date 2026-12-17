"""Formal evaluation protocol for RoboDojo (applied when a suite version is frozen).

- Evaluated entries: every entry outside a counterfactual group and the first member of each
  group (its OOD condition "A").
- 25 episodes per entry. RoboDojo scenes come from pinned layout files kept in this repo
  (env/layouts/), and a seed selects one of them, so the eval seeds are the entry's own
  validated layout seeds.
- Steps per episode: the platform's own episode limit.
"""

from xsteer.suite_builder import primary_entry_ids

TRIALS = 25


def eval_spec(entry, entries):
    if entry.entry_id not in primary_entry_ids(entries):
        return None
    return {"eval_seeds": list(entry.seeds)}


def standard_spec(task):
    """The mother task itself (xsteer/standard.py) on the official evaluation layouts.

    Before evaluating, download the full official Assets/Eval_Layout/RoboDojo from the RoboDojo
    root: ``HF_REVISION=1127bda94f172d757386945af3eb3a6754d1a4e6 bash scripts/init_assets.sh``
    (the revision our pinned layouts came from). Layout set 0 (arx_x5/0/) is used; the native
    seed indexes its sorted layout list, so seeds 0..24 are each task's first 25 layouts.
    Our variants keep their own pinned layouts (env/layouts/).
    """
    return {"eval_seeds": list(range(TRIALS)), "task_kwargs": {"layout_set": 0}}
