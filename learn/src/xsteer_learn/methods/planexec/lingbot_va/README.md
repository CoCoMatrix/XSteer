# LingBot-VA executor (S1): g1 canvas at the front of the context

RoboTwin post-training on [LingBot-VA](https://github.com/Robbyant/lingbot-va) (an autoregressive video-action world model on a Wan2.2-5B base). The training method follows upstream; the only change is that each sample places the S2 canvas image (the g1 annotation image) as a prefix at the very front of the sequence.

The upstream code is unmodified and pinned to commit `7c6ffa9`. This directory hooks in by replacing the dataset class, adding the prefix to the model input, and replacing `forward_train`.

| File | Purpose |
|---|---|
| `convert.py` | Takes g1 annotations plus the official raw hdf5 and produces samples split by subtask: latents of the three cameras, 16-dim end-effector actions, text embeddings, and latents of the prefix images |
| `dataset.py` | Outputs the same tensors as upstream `LatentLeRobotDataset`, plus `prefix_latents` |
| `model_patch.py` | Attention mask, RoPE positions, and timestep for prefix tokens |
| `train.py` | Reuses the Trainer from upstream `wan_va/train.py`, including FSDP, optimizer, flow matching, and loss |
| `check_prefix.py` | Checks that, under the same noise, the model output differs with and without the prefix |

## Reproduction

The steps below start from scratch; all commands run from `learn/`. Code (including upstream) lives inside the repository; weights, data, and outputs are large and can go in any directory, referred to below as `$WORK` and passed in via command-line arguments.

Hardware: training needs 2 GPUs with at least 80 GB, about 48 GB per GPU (measured on H20); conversion needs a single GPU.

### 1. Upstream code (pinned commit)

Clone the upstream code into `third_party/lingbot-va/` inside the repository (already in `.gitignore`, not committed with this repository) and pin it to `7c6ffa9`. This directory imports `wan_va/` from it at runtime; other commits are not guaranteed to work. `--lingbot-root` points to this location by default.

```bash
git clone https://github.com/Robbyant/lingbot-va.git third_party/lingbot-va
git -C third_party/lingbot-va checkout 7c6ffa9
```

### 2. Environment

This baseline uses its own environment (Python 3.11, CUDA 12.8), separate from the simulator environment.

```bash
uv venv --python 3.11 $WORK/envs/lingbot
source $WORK/envs/lingbot/bin/activate
uv pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r src/xsteer_learn/methods/planexec/lingbot_va/requirements.txt
uv pip install -e .. -e .   # the benchmark at the repository root, then learn/
```

- flash-attn is not needed: without flash-attn, `train.py` installs a placeholder module, and training uses only flex attention.
- The upstream `lerobot` dependency is not needed either; we replace its dataset class.
- Self-test (no GPU needed): `pytest tests/test_planexec_lingbot_va.py`.

### 3. Weights

The starting point is `lingbot-va-base` (about 23 GB, including transformer, vae, text_encoder, tokenizer). Conversion uses its VAE and umT5 text encoder.

```bash
hf download robbyant/lingbot-va-base --local-dir $WORK/models/lingbot-va-base
# In mainland China you can set HF_ENDPOINT=https://hf-mirror.com; on ModelScope it is Robbyant/lingbot-va-base
```

Do not start from `lingbot-va-posttrain-robotwin`; see "Key design" below for why.

### 4. Data

The data is released with the XSteer benchmark and is not prepared separately for this baseline. Two parts are needed:
- **g1 annotation run** (`--run`): each task's `manifest.json` and `parts/*/<stage>/steer/`, containing overlay.jpg, start.jpg, goal.png, steer.json, L_rich.json, etc.;
- **Official RoboTwin demo_clean raw data** (`--raw-root`): HF `TianxingChen/RoboTwin2.0` pinned at revision `981caec`, using the bench raw layout `new/<task>/<task>/aloha_agilex/data/episode<N>.hdf5`. For the downloader, see bench `platforms/robotwin/RAW_TO_G1.md`.

Only the 40 training tasks in bench `tasks/manifests/train_split.json` are used; the annotation run also contains only these 40.

### 5. Conversion and training

```bash
M=xsteer_learn.methods.planexec.lingbot_va
MODEL=$WORK/models/lingbot-va-base
DATA=$WORK/data/lingbot_g1        # conversion output, about 15 GB for 40 tasks

for i in 1 2; do  # one shard per GPU, resumable; on a single GPU use --shard 1/1
  python -m $M.convert convert --run <g1 annotation run> --raw-root <demo_clean root> \
     --model $MODEL --bench .. --output $DATA --shard $i/2 --device $((i-1)) &
done; wait
python -m $M.convert index --output $DATA   # merge into index.jsonl

TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m torch.distributed.run --nproc_per_node=2 -m $M.train \
   --model $MODEL --data $DATA \
   --save-root $WORK/outputs/lingbot_va/<exp> --prefix-keys overlay
```

- On 2 H20s, conversion takes about 100 minutes and training about 0.8 s/step.
- Checkpoints are saved in `<save-root>/checkpoints/checkpoint_step_<N>/transformer/`.
- To check that the annotation image takes effect: `python -m $M.check_prefix --model $MODEL --data $DATA`.

`--prefix-keys` specifies the prefix images and their order. Options:
- `overlay`: all elements drawn on one image, i.e. the annotation's overlay.jpg, with contact-point stars;
- `box`, `trace`, `point`: one image per element type, drawn on start.jpg with the bench g1 renderer;
- `start`: the first frame with no marks;
- `goal`: the goal image.

For example, `--prefix-keys box trace point goal`. All prefix images are computed during conversion, so switching schemes does not require reconversion.

## Key design

- **The sample unit is a g1 subtask** `[start, end)`, equivalent to one upstream `action_config` segment. The text is the subtask instruction from `L_rich`. One frame is sampled every 4 rows, taking 1+4k frames, at least 2 latent frames; subtasks that are too short are skipped.
- **Prefix**: each image is resized to 256×320 the same way as the head camera and encoded by the VAE into 1 clean latent frame, i.e. 80 tokens. Rules:
  - All tokens in the sequence can see the prefix, regardless of causality and the attention window.
  - Prefix tokens see each other bidirectionally but cannot see other tokens in the sequence. So at inference time the prefix can be computed once and reused from the KV cache.
  - RoPE: the frame index is placed before video frame 0 (`-P … -1`); the spatial position uses the rows of the head camera within the T-shaped latent, so marks drawn on the image align with positions in the head view.
  - Timestep is 0, using the video's conditioning embedding; no loss is computed.
  - With P=0 the model is exactly equivalent to upstream.
- **Dropout**: with probability `--prefix-drop-prob` (default 0.1) all prefixes are dropped, so the model also works with text alone; text CFG dropout keeps the upstream 0.1. When a sample is missing a requested image, by default only that image is dropped (`--prefix-missing drop`).
- **Actions**: following the upstream RoboTwin approach, end-effector poses are used. The 16 dims are, in order: left-arm pose 7 dims (xyz + quaternion in RoboTwin's native order), left gripper, right-arm pose 7 dims, right gripper, all relative to the pose of the sample's first row. The hdf5 `action/*` is used, which equals RoboTwin's next-row `endpose`. Normalization uses the upstream RoboTwin quantile statistics.
- **The starting weights are `lingbot-va-base`**, not `posttrain-robotwin`: the latter was trained on the official 50 tasks, which include the 10 tasks held out for Instruct evaluation.

## Verified (2026-11-26)

- `empty_emb.pt` is element-wise identical to the official one; video latent statistics are close to the official samples; prefix latents decode back to match the original images.
- 5-step training on a single GPU: loss is normal and the checkpoint saves successfully. `check_prefix`: the mean output difference with vs. without prefix is 0.16 for video and 0.03 for actions.
- `tests/test_planexec_lingbot_va.py`: mask rules and RoPE positions, 4 tests pass.

## Inference and evaluation

`LingbotVAExecutor` in `infer.py` is `executor: lingbot_va` of `policies/planexec_s1`. It calls the upstream `VA_Server` code directly (scheduler, CFG, streaming VAE, action normalization) and adds only three things around it:

- **Per-subtask inference**: whenever the S2 text, canvas, or goal image changes, a new subtask starts: the KV cache and streaming VAE are cleared, the text is re-encoded, and the prefix images get one forward pass first (timestep 0, seeing only each other) and are put into the cache. These slots are marked as pinned, so they are not evicted when the attention window evicts old tokens. The cache size is increased by the number of prefix tokens.
- **Actions**: the 16-dim end-effector poses are relative to the pose at the start of the subtask; they are added back with the upstream client's `add_init_pose` and sent to bench as absolute `ee` actions.
- **Action chunks**: `frame_chunk_size` (default 2) latent frames × 16 actions; the first chunk of a subtask skips frame 0 (the observation itself), so it has only 16 actions. Within a chunk, an observation is taken every 4 actions as a keyframe (bench `observe`). After the whole chunk executes, the keyframes and predicted actions are put into the KV cache (upstream `compute_kv_cache`), and then the next chunk is generated.

The bench side needs RoboTwin support for `ee` actions (`platforms/robotwin/policy_io.py`): the observation adds `<arm>_ee_pose` (RoboTwin endpose, xyz + wxyz, the same convention as the training data); policy_io converts `ee` actions to joint targets with MPLib's `plan_screw`, the same planner the bench expert uses. During evaluation the robot only has a placeholder planner for joint trajectories, so RoboTwin's built-in `take_action('ee')` cannot be used; the adapter itself is unchanged.

S1 serves in the lingbot environment; S2 and evaluation run in the robotwin environment:

```bash
# S1 (lingbot environment, from the bench root)
python scripts/serve_policy.py --policy <learn>/policies/planexec_s1 --port 8020 --set \
   executor=lingbot_va checkpoint=<save-root>/checkpoints/checkpoint_step_<N>/transformer \
   lingbot_model=<lingbot-va-base> device=cuda:0
# S2 (robotwin environment; the openai backend key comes from an environment variable)
python scripts/serve_policy.py --policy <learn>/policies/planexec_s2 --port 8021 --set \
   planner=openai coord_output=canvas "elements=[box,trace,point]"
# Evaluation
platforms/robotwin/env/run_instruct.sh scripts/evaluate.py --platform robotwin \
   --s1 127.0.0.1:8020 --s2 127.0.0.1:8021 --s2-interval 32 \
   --system "planexec:s1=lingbot_va,s2=openai-canvas" --entry RT-SPA-001 --seeds 1 --video
```

`--s2-interval 32` corresponds to one action chunk; S2 only plans between chunks anyway. Single-GPU inference uses about 24 GB of GPU memory.

## Verified (2026-11-27)

- bench `ee` actions: RoboTwin's live endpose matches `state/*_ee_poses` in the training hdf5 (left-arm initial pose [-0.298, -0.314, 0.942, 0.70, 0, 0, 0.714]). With the current pose as the target, the joints do not move; raising the left gripper 2 cm over 10 steps actually reaches 1.84 cm, with orientation unchanged and the other arm not moving. IK takes 2.7 s the first time (building the planner), then about 8 ms per step.
- Closed-loop smoke test (checkpoint 1000, RT-SPA-001, 1 seed, S2 canvas mode): all 500 steps ran without errors; the task failed. The left arm reached toward the correct cup and the gripper descended to the cup rim, but did not pick it up, and the cup was pushed away. S2 wrongly judged the grasp complete at step 144 and issued the place, then returned to grasping at step 224. Timing: S1 about 15 s per chunk, S2 about 8 s per call, about 620 s per episode.

## Not done yet

- Formal evaluation with a fully trained checkpoint (multiple entries, multiple seeds).
- The S2 canvas has no contact-point stars, while the overlay.jpg used in training does (waiting for a bench interface change to add `contact`).
