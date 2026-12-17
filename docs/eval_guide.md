# XSteer Bench formal evaluation guide (v1.0)

Quick start for official scores. For the full rules see Section 5 of [evaluation.md](evaluation.md); for how RoboTwin layouts are chosen and their file format see [platforms/robotwin/README.md](../platforms/robotwin/README.md).

## What v1.0 tests

Official scores are always run with `--suite instruct`. It tests only the first member of each counterfactual group (A, i.e. the OOD condition) and all standalone tasks not in a group; B entries are still in the suite but are not evaluated. Seeds, episode counts and step limits are all in `suites/<platform>/v1.0.json`; you do not pass them yourself.

| Platform | Evaluated entries | Episodes per entry | Seeds | Per-episode step limit | Total episodes |
| --- | --- | --- | --- | --- | --- |
| LIBERO | 30 | 25 | 0–24 (first 25 official initial states) | 600 (spatial/object/goal), 700 (libero_10), Composition 1000 | 750 |
| RoboCasa365 | 26 | 25 | 0–24 | 900, Composition 1500 | 650 |
| RoboCasa GR1 | 36 | 10 | 100000–100009 | 720, Composition 1440 | 360 |
| RoboTwin | 30 | 25 | Expert-screened seeds (first 25 per entry), restored from layout files | Platform default | 750 |
| RoboDojo | 27 | 25 | Layouts pinned in the repo | Platform default | 675 |

RoboCasa365's 5 Novel tasks are still candidates and are not in v1.0.


## Setup

1. Install the core package with asset support: `pip install -e ".[serve,assets]"`.
2. Install each platform you evaluate in its own environment (`platforms/<platform>/env/`), with
   `PYTHONPATH` pointing to the repo root and `XSTEER_OUTPUT` set to where results should go.
3. Serve your policy from its own environment: `python scripts/serve_policy.py --policy <dir> --port 8000`
   ([evaluation.md](evaluation.md) Section 3 shows how to wrap a model).

## Running the evaluation

Run `scripts/evaluate.py` with `--suite instruct` and do not pass `--max-steps`. Without `--suite` the default is still `dev`, and those runs do not count as official scores.

```bash
# S1 only
python scripts/evaluate.py --platform robocasa365 --suite instruct \
  --s1 <host>:<port> --video --run-id <name>

# S1 + S2
python scripts/evaluate.py --platform libero --suite instruct \
  --s1 <host>:<port> --s2 <host>:<port> --s2-interval 40 --video --run-id <name>
```

- **Check the counts at start**: the first line prints `<platform> suite v1.0: N entries, M episodes (formal evaluation)`; N and M should match the table above.
- **Trial run**: add `--seeds 1` to run only the first seed of each entry. Keep trial run-ids separate from official ones.
- **Multi-machine parallel**: use `--entry` to split entries across machines, one `--run-id` per machine, and report them together at the end. `--entry` can only name evaluated entries; naming a B entry raises an error.
- **Resuming**: rerun with the same `--run-id`; episodes that already have results are skipped.
- Results are in `$XSTEER_OUTPUT/runs/<run_id>/results.jsonl`, or set a location with `--output`.

## Platform-specific notes

**RoboTwin** expert-checks every eval seed before the episode. The adapter first runs the reference solver on the scene and, if it fails, moves to the next scene seed derived from the eval seed. An episode therefore takes about twice as long as the policy rollout alone.
`--suite dev` and `check_task` build scenes from the seed without the check.

**RoboCasa365 / GR1**: scenes are generated from the seed and are identical across machines. Assets must be complete; in an environment missing aigen objects, the related tasks raise errors. GR1 actions must not include `waist_joint_pos`.

**LIBERO**: seeds 0–24 are the first 25 of the 50 official initial states. The step limit is taken automatically from the suite the parent task belongs to, no longer a uniform 800.

**RoboDojo**: the layout files are in the repo (`platforms/robodojo/env/layouts/`); no extra setup needed.

## Scoring

One command merges multiple runs and gives success rate and Wilson 95% confidence interval per system and split:

```bash
python scripts/report.py --platform robocasa365 --suite instruct <run_id or dir> [<run_id> ...]
```

- Outputs one row per split (semantic / spatial / rebind / motion / composition), with the overall result in the last row.
- It notes "X/M planned episodes have a result"; X less than M means the run is not finished, and the numbers cannot be used as final scores.
- Only results run with v1.0 are counted; rows from dev or other versions are ignored. `--any-suite` relaxes this, but steps and seeds may differ, so it is not recommended.

## FAQ

| Situation | Cause / what to do |
| --- | --- |
| Error "not part of the formal evaluation" | `--entry` named a B entry. Formal evaluation does not test B; to run B use `--suite dev`. |
| RoboTwin error: no expert-solvable reset | The reference solver failed on 32 scene seeds in a row for that seed; check the RoboTwin install (assets, planner). |
| Printed entry or episode count does not match the table | `--suite instruct` was omitted, or the suite file was modified. |

**Do not**

- Do not edit or regenerate `suites/*/v1.0.json`. To change the rules, release a new version; `build_suite` refuses to overwrite existing versions.
- Do not add `--max-steps` or `--seeds` for official scores.
