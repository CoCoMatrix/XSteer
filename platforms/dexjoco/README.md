# DexJoCo (dexterous hands and bimanual)

DexJoCo v1.1 (`a02e9cf`), MuJoCo; 11 official training tasks, 1,100 rand_obj demonstrations.
The platform implementation includes a unified adapter, state snapshots and 8 groups of new steering tasks (16 conditions).

## Tasks

Training uses the [11 official tasks](training_tasks.json); their g1 annotations are on Hugging Face ([COCOMatrix/XSteer](https://huggingface.co/datasets/COCOMatrix/XSteer)). Evaluation uses a separate set of [8 steering task groups](evaluation_tasks.json), 16 conditions in total. Self-check: 5 seeds for each of the 16 conditions; all 16 conditions meet the bar, 70 of 80 runs succeed ([check_task results](reports/check_task_final.json)).

## Running the task self-check

```bash
python scripts/build_suite.py --platform dexjoco
python -m pytest platforms/dexjoco/tests -q
python scripts/check_task.py --platform dexjoco --output /output/dexjoco-check
```

The check_task physics solver needs training reference trajectories; see the
[task reproduction notes](TASKS.md) for configuring the reference files. Without the reference trajectories, do not claim that solvability verification passed.
All new tasks are registered separately and never appear in the training data.
