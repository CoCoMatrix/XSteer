# LIBERO (single-arm)

The 40 tasks of the original LIBERO provide the training demonstrations; LIBERO provides the evaluation perturbations and candidate tasks. The initial integration was implemented by [ChenyuZhangX](https://github.com/ChenyuZhangX).

**Versions**: Plus `4976dc30028e805ff8094b55501d532c48fec182`; raw replay uses RLinf/LIBERO `0c5e40cc4ae63e09c14e7df6f74481e9ee8585f7`. Both use robosuite 1.4.0, with MuJoCo 3.2.3 / 3.3.2 respectively; full dependencies are in [env/](env/). The two environments are kept separate so that the identically named libero packages and the simulator versions do not overwrite each other.

Install: `bash platforms/libero_plus/env/install.sh "$runtime" "$XSTEER_DATA/libero_plus/raw"`. Plus additionally requires extracting the [pinned asset archive](https://huggingface.co/datasets/Sylvest/LIBERO-plus/blob/dd2bd61b7d9a6fef1abc52d606e983b41886a149/assets.zip), stripping the archive's nested directory prefix, and placing its `assets/` at `$runtime/plus/libero/libero/assets/`. Before extracting, verify the archive SHA-256 `96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf` against [plus-assets.lock.json](env/plus-assets.lock.json). Download, replay and environment variables are described in [RAW_TO_G1.md](RAW_TO_G1.md). The main camera is `agentview` (256×256), the TCP is `gripper0_grip_site`, single arm `main`; the object side is `gt` (visible segmentation, center of the joint AABB of the visual geometries).

The HDF5 training RGB is 128×128 in OpenGL image orientation; to get an upright image, only flip vertically with `img[::-1]`, never `img[::-1, ::-1]` (that mirrors left and right). Evaluation RGB is 256×256; points, boxes and trajectories use normalized coordinates. After restoring a state, the native visual update is executed, including the stove burner alpha.

## Status

| Deliverable | Status | Command |
|---|---|---|
| Task list | [40 training tasks](examples/training_tasks.json) (g1 annotations on Hugging Face: [COCOMatrix/XSteer](https://huggingface.co/datasets/COCOMatrix/XSteer)); [190 candidate evaluation scenes](examples/evaluation_tasks.json), 29 accepted, the rest pending screening | |
| Environment and adapter | Local smoke test passes; standard tasks load the official init_states, seed taken modulo the number of initial states | `pytest platforms/libero/tests/test_smoke_libero.py` |
| New tasks | 53 accepted: Semantic 14, Spatial 14 (incl. TwoBowls 2), Rebind 7, Composition 12, Motion 6 | `python scripts/check_task.py --platform libero` |

TwoBowls defines left and right from the agentview image perspective, bound by initial position. `solve` sets the target bowl's free joint directly and then lets physics settle it; this only verifies that the success criterion can be satisfied and that the left and right conditions are mutually exclusive, not that an arm policy can complete the task.

## Instruct environments

The [illustrated task cards](../../docs/task_cards/libero.md) show the 30 confirmed environments by unique Env ID (the 29 variant scenes in the table below plus the TwoBowls example), corresponding to 53 Instruct entries. Each card shows one representative instruction, an image, the parent task, the success condition and the design rationale; the full set of accepted A/B entries remains in the suite.

The candidate list has 190 scenes in total (Standard 40, Semantic 16, Spatial 16, Rebind 16, Motion 6, Composition 6, Novel 90); scene files and layouts all ship with the package. The dev suite registers only accepted scenes, plus a standalone TwoBowls teaching example with two instructions (left and right).

| Group | Accepted scenes | English conditions | Scene IDs | Accepted on |
|---|---:|---:|---|---|
| Semantic | 7 | 14 | 001, 002, 007, 009, 011, 013, 014 | 2026-11-24 |
| Spatial | 6 | 12 | 001, 003, 004, 006, 013, 016 | 2026-11-24 |
| Rebind | 4 | 7 | 001 (B only), 002, 005, 012 | 2026-11-24 |
| Motion | 6 | 6 | 001, 005, 006, 008, 009, 010 | 2026-11-23 |
| Composition | 6 | 12 | 001, 003, 006, 009, 010, 011 | 2026-11-23 |
| Total | 29 | 51 | plus 2 TwoBowls entries, 53 in total | |

Acceptance on 2026-11-24: 48 Semantic, Spatial and Rebind candidates were run through `check_task` in the Plus environment (seeds 1, 3, 5, 7, 9). All Spatial and Rebind candidates passed; Semantic 003 and 005 failed because the substituted apple and avocado were still rolling in the initial state. The owner reviewed the initial frame and the frames after the A/B solves one by one and selected the 17 scenes in the table above. The remaining candidates, Standard and Novel stay in the list but are not registered; the branch `libero/instruct` has the version with everything registered. The previously removed Composition 002, 004, 005, 007, 008, 012 and Motion 002, 003, 004, 007 are not in the main repo.

The [per-task environment check table](examples/instruct_environment_check.csv) lists the scene file, conditions and tested seeds of each registered scene.

From the repo root, in an installed Plus environment, you can run the self-check per entry.

```bash
python scripts/build_suite.py --platform libero --version dev
python scripts/check_task.py --platform libero \
  --entry libero-semantic-001-a libero-semantic-001-b libero-rebind-001-b
```

The following example loads one entry from the dev suite.

```python
from platforms.libero.adapter import LiberoAdapter
from xsteer.schema.suite import load_suite

suite = load_suite("suites/libero/dev.json")
entry = next(e for e in suite.entries if e.entry_id == "libero-semantic-001-b")
env = LiberoAdapter()
try:
    obs = env.reset(entry, entry.seeds[0])
    print(obs["instruction"], obs["image"].shape)
    env.step(env.noop_action())
finally:
    env.close()
```

**Initial states and scoring.** `LIBERO_CONFIG_PATH/config.yaml` points to the assets and official initial states of the pinned Plus version. Standard and Novel candidates restore their own task's initial states and use the native goal predicates. The other variants share initial-state indices with their parent task; A/B only switches the English instruction and the criterion. Each reset samples by `seed % 50` and verifies the SHA-256 of the source initial-state library. The 25 scenes with substituted objects additionally carry [initial-state corrections](tasks/instruct_states/). Each file records only the MuJoCo state columns that change across the 50 layouts and their values, including the positions of the substituted objects after settling on their actual collision surfaces. The [scene definitions](tasks/instruct_scenes/) and the [fixed object and obstacle layouts](tasks/instruct_layouts.json) ship with the Python package.

The placement criteria of the variants check that the gripper has released and the object is supported. Ordered compositions require the native predicates to hold in sequence; triggering a forbidden condition records a failure. For Motion, the visual and collision surfaces share the same MuJoCo geometry. `reset_issues()` returns known issues of the current initial state.

`check_task` uses a state solver to check that the goal can be satisfied and that paired conditions can be distinguished. The tests in the environment check table only cover loading, camera, instruction, simulation stepping and scoring calls.

## Known pitfalls

- TwoBowls keeps the native `On`. A bowl can satisfy `On` while the robot is still touching it. The left and right conditions each exclude the state in which the other bowl is also on the plate.

## Licenses

- The actual [LICENSE](https://github.com/RLinf/LIBERO/blob/0c5e40cc4ae63e09c14e7df6f74481e9ee8585f7/LICENSE) of the LIBERO code is MIT, copyright Lifelong Robot Learning. The pinned [RLinf/LIBERO LICENSE](https://github.com/RLinf/LIBERO/blob/0c5e40cc4ae63e09c14e7df6f74481e9ee8585f7/LICENSE) retains the same text.
- The data license conflicts across sources: the [upstream README](https://github.com/RLinf/LIBERO/blob/0c5e40cc4ae63e09c14e7df6f74481e9ee8585f7/README.md#license) says CC BY 4.0; the [pinned data card](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/blob/f13aa24a3da8c43c7225569f28c562979fa0e35a/README.md) actually used says Apache-2.0. Both statements are kept here; we do not decide which one overrides the other.
- No separate LICENSE was found in the pinned LIBERO asset tree; the MIT license at the code root is not sufficient to establish independent licensing of all third-party assets.
- The [pinned LIBERO-Plus source](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) has no LICENSE; the [Plus asset data card](https://huggingface.co/datasets/Sylvest/LIBERO-plus/blob/dd2bd61b7d9a6fef1abc52d606e983b41886a149/README.md) declares MIT. A data card declaration cannot substitute for the missing code license. This annotation package comes only from the original demonstrations and contains no new Plus assets.

Goal images come from the training demonstrations and must not be used as future frames during evaluation.
