# SimpleICL on XSteer

Fine-tunes [SimpleICL](https://github.com/simpleicl/simple-icl) (in-context robot learning: a demo
video in context, Wan2.2-TI2V-5B video expert + action expert) on the training data of one XSteer
platform, starting from the released `shared_ctx` checkpoint, and serves it for the Imitate and
Instruct tracks through [policies/simpleicl](../../../../policies/simpleicl).

| Platform | Training data | Cameras | State / action |
|---|---|---|---|
| LIBERO | openpi LIBERO (`physical-intelligence/libero`) | agentview + wrist, 224×448 | 8 / 7 (OSC delta, gripper) |
| RoboTwin | RoboTwin 2.0 `aloha-agilex_clean_50` | head on top, both wrists below | 14 / 14 (absolute joints) |
| RoboCasa365 | RoboCasa365 v1.0 target, 50 tasks | left, wrist, right | 16 / 12 (base, mode, OSC, gripper) |

## Files

| File | Role |
|---|---|
| `prepare_libero.py`, `prepare_robotwin.py`, `prepare_robocasa365.py` | Convert the official data to SimpleICL's LeRobot v2.1 layout with mp4 videos, `dataset_stats.json`, and `meta/conditions.json` (four other episodes of the same task as in-context demos) |
| `stats.py` | Dataset statistics, copied from the upstream converter |
| `configs/{data,task}/xsteer_*.yaml` | Hydra data and task configs (`task=xsteer_<platform>_shared_ctx`); paths come from `SIMPLEICL_DATA` and `SIMPLEICL_CACHE` |
| `video_utils.patch` | Decode training videos with PyAV (for torchvision builds without `VideoReader`) |
| `train.py` | Upstream trainer, initialised from the released checkpoint named by `SICL_INIT` (LoRA and action-expert tensors load where shapes match; the action encoder and head are new) |
| `train.sh` | One-node launcher: text-embedding cache, then `accelerate` + DeepSpeed ZeRO-1, bf16 |
| `build_demos.py` | Optional instruction → demo-video table for entries without a demo |

## Steps

```bash
# 1. Upstream code at the revision these configs were written for, plus this method's files
git clone https://github.com/simpleicl/simple-icl && cd simple-icl && git checkout ee1e184
git apply $LEARN/src/xsteer_learn/methods/simpleicl/video_utils.patch   # optional, see above
cp $LEARN/src/xsteer_learn/methods/simpleicl/configs/data/*.yaml sim/src/simpleicl/configs/data/
cp $LEARN/src/xsteer_learn/methods/simpleicl/configs/task/*.yaml sim/src/simpleicl/configs/task/
# install sim/ as the upstream simulation guide describes (environment `simpleicl-sim`)

# 2. Data
export SIMPLEICL_DATA=/data/simpleicl SIMPLEICL_CACHE=/data/simpleicl/cache
python prepare_libero.py <openpi_libero_dir> $SIMPLEICL_DATA/libero 32
python prepare_robotwin.py <aloha-agilex_clean_50_dir> $SIMPLEICL_DATA/robotwin 32
python prepare_robocasa365.py <robocasa_v1.0_target_dir> $SIMPLEICL_DATA/robocasa365

# 3. Train (one node, 8 GPUs; the runs used 5 epochs for LIBERO and RoboTwin, 30k steps for RoboCasa365)
export SIMPLEICL_SRC=$PWD/sim/src WAN_MODEL=<Wan2.2-TI2V-5B> SICL_INIT=<SimpleICL/shared_ctx/model.pt>
bash train.sh libero runs/libero-shared_ctx

# 4. Serve and evaluate (bench root)
python scripts/serve_policy.py --policy simpleicl --port 8000 \
  --set platform=libero simpleicl_src=$SIMPLEICL_SRC wan_model_dir=$WAN_MODEL \
        run_dir=runs/libero-shared_ctx checkpoint=runs/libero-shared_ctx/checkpoints/weights/step_XXXXXX.pt
python scripts/evaluate.py --platform libero --suite imitate --s1 localhost:8000
```

Imitate entries carry their demo video (`obs["demo"]["uri"]`). For Instruct entries the policy looks
the instruction up in the `demos` table, if given (`build_demos.py <suite.json> <dataset_dir> <out.json>`:
the first training episode of the entry's base task).
