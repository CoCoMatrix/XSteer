# New tasks and physics-solver reproduction


`tasks/__init__.py` registers 8 groups of new tasks; `variants/instruct/` registers 16 conditions, 5 seeds per condition.
The test list is in `evaluation_tasks.json`. These tasks never appear in the training data.

| Task | Condition change |
|---|---|
| HammerGuard | Spatial constraint on the striking operation |
| GlassesBarrier | Path condition passing an obstacle |
| GlassesContainers | Placing into different containers |
| OrderedGlasses | Folding order combinations |
| TwoFoods | Food object selection |
| TwoPlants | Plant target selection |
| OrderedIpad | Button sequence |
| GlassesRegion | Placement region |

The list and SuiteEntry are authoritative for the exact conditions and splits. The solver executes robot control; forcing object
states or relaxing success thresholds must not substitute for completing the task. State snapshots include the native task's history buffers and success state,
for `get_state`/`set_state` continuity; tests cover restoring the hammer impact history.

The physics-solver references are in the local `dexjoco-task-references-v1.tar.gz` candidate package, which includes a SHA256 manifest.
After extracting, point `REF` to that directory:

```bash
export XSTEER_DEXJOCO_CALIBRATION="$PWD/platforms/dexjoco/calibration.json"
export XSTEER_DEXJOCO_IPAD_REFERENCE="$REF/ipad_reference.npz"
export XSTEER_DEXJOCO_GLASSES_REFERENCE="$REF/fold_glasses_reference"
export XSTEER_DEXJOCO_HAMMER_REFERENCE="$REF/hammer_reference"
export XSTEER_DEXJOCO_FOOD_REFERENCE="$REF/pick_bucket"
export XSTEER_DEXJOCO_WATER_REFERENCE="$REF/water_reference"
export XSTEER_DEXJOCO_ORDERED_GLASSES_REFERENCE="$REF/ordered_glasses_reference"
export XSTEER_DEXJOCO_RENDER_MODE=on_demand
export OPENBLAS_CORETYPE=HASWELL OPENBLAS_NUM_THREADS=1
export NPY_DISABLE_CPU_FEATURES="AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python scripts/build_suite.py --platform dexjoco
python scripts/check_task.py --platform dexjoco --output /output/dexjoco-check
```

Alternatively, place these files under `$XSTEER_DATA/dexjoco/raw/` to use the solver's default paths.
The references contain the original official demonstration controls and recorded controls for the ordered variants; they are not segmentation input for the generic annotator.
A task's `solve` may be task-specific; the training annotator's segmentation must not borrow these solving steps.

`check_task` checks that a task builds, is non-trivial, is solvable, and that counterfactual conditions are distinguishable; a passing entry in the summary does not mean
every seed succeeded. `reports/` keeps the actual per-condition results of the current branch.

## Current verification results

check_task was rerun for 16 conditions × 5 seeds under the full CPU configuration: 16/16 conditions pass, 70/80 seeds succeed.
All 80 runs come from this round's full run; older partial reruns are not merged. See reports/check_task_final.json.
Container B seed 4 changed from success to failure relative to the old configuration; the other seeds' results are identical.
A is 4/5 and B is 4/5, both meeting the 80% condition threshold.

Reproduction must set the CPU variables above before importing NumPy.
