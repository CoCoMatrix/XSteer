# OpenWAM executor (S1): annotation image at the front of the context

Fine-tuning on RoboTwin, LIBERO, RoboDojo, and RoboCasa GR1 with [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) (a dual-system architecture: a video DiT and an action DiT with joint self-attention, on a Wan2.2-TI2V-5B base). The starting point is the pretrained base OpenWAM-Alpha-Pretrain-Foundation-Model. Training uses OpenWAM's own trainer (Hydra + Accelerate + DeepSpeed); the upstream code is unmodified and pinned to `66b047b`. This directory does three things: registers the dataset, adds a prefix to the model, and wraps inference.

Relationship to the [LingBot-VA adapter](../lingbot_va/README.md): for how S1 receives S2 instructions, the approach is the same as LingBot (subtasks as the sample unit, annotation images as the prefix, text from either L_rich or text coordinates). The model's own conventions (action representation, image tiling, inference procedure) follow the corresponding upstream OpenWAM approach for each platform.

| File | Purpose |
|---|---|
| `platforms.py` | **One spec per platform** (`PlatformSpec`): which cell of the L-shaped image each camera goes in, how raw data is read, state and action vectors, bench action type and conversions. Both training and inference take these from here |
| `common.py` | Shared by training and inference, platform-independent: L-shaped tiling, prompt wrapping, min-max normalization (`Normalizers` reads out the platform), the 80-dim unified layout |
| `prepare.py` | Builds the index from g1 annotations, copies each subtask's steer.json / start.jpg / goal.png locally, and computes normalization statistics |
| `data.py` | Dataset `xsteer_g1`: sliding windows within a subtask, prefix images drawn online, L_rich or text coordinates |
| `model_patch.py` | Sequence, mask, RoPE, and timestep for prefix tokens |
| `train.py` | Registers the dataset, applies the patches, and runs upstream `scripts/train.py` |
| `infer.py` | `executor: openwam` of `policies/planexec_s1` |
| `gr1_convert.py` | GR1: LeRobot (joint44 + mp4) → per-task HDF5 cache (ego_view JPEG, joint44, EEF33) |
| `gr1_kinematics.py`, `gr1_chain.json` | GR1 dual-arm forward/inverse kinematics (pure numpy, chain parameters exported from MuJoCo), shared by training conversion and inference IK |
| `gr1_export_chain.py` | Exports `gr1_chain.json` in the GR1 simulation environment, and replays recorded data to verify joint order, FK, finger state, and IK |
| `configs/dataloader/xsteer_g1.yaml` | Dataset config (added via the Hydra searchpath) |

## Platforms

The platform is determined by `prepare.py --platform` and written to the `platform` key of `normalization_stats.npy`; the trainer copies this file into the checkpoint, and at inference time it is read from the checkpoint to select the spec automatically, **so it does not need to be configured again in deploy.yml**. Files without this key (data and checkpoints from before platform support) are treated as robotwin. On the first inference call, the observation is checked for the camera and state keys the platform requires, and an error is raised if they do not match.

| | robotwin | libero | robodojo | robocasa_gr1 |
|---|---|---|---|---|
| Arms / dims | Dual-arm, 20 dims (per arm xyz + rot6d + gripper) | Single-arm, 10 dims, unified layout 0–9 | Dual-arm, 20 dims | Dual-arm + waist + two Fourier hands, 33-dim EEF33 (upstream `robocasa_gr1`: per arm xyz + rot6d + hand 6, waist 3; unified layout 0–8/10–15/34–42/44–49/68–70) |
| L-shaped image | head / left wrist / right wrist | front (agentview) / wrist / black | head / left wrist / right wrist (640×480) | egoview / black / black (upstream GR1 layout) |
| Proprioceptive state | Absolute end-effector pose | Absolute end-effector pose (xyz + rot6d + gripper opening [-1, 1]), **separate normalization** | Absolute link6 pose, **transformed from the environment frame to each arm's base frame** (upstream dual-X5 calibration, consistent with pretraining); gripper 0 closed, 1 open | End-effector pose from joint angles via FK (robot base frame, same as upstream `GR1Kinematics`), hands as robocasa's 6-dim finger state, waist 3; **separate normalization** |
| Actions | Absolute end-effector pose of the next row (bench `ee`) | Native OSC delta command of the same row `[Δxyz, rot6d(Exp(Δaxis-angle)), gripper open command]` (bench `delta_ee`; conversion multiplies by the controller output_max 0.05 / 0.5) | Pose of the next row (base frame), converted back to the environment frame at inference time for the native IK (bench `ee`) | Teleoperation commands (arm joints of the joint44 action converted to poses via FK, 6-dim hand commands, waist target); at inference time IK solves back to arm joint angles and sends bench `joint` (hand commands and waist target passed through directly) |
| Raw data | `new/<task>/.../episode_*.hdf5` | `data/<demo>` in `<suite>/<task>_demo.hdf5`; images flipped vertically to upright (the bench convention) | `<task>/arx_x5/data/episode_*.hdf5` from HF `RoboDojo-Benchmark/RoboDojo`; **images decoded with PIL** (this version stores true RGB; upstream's `cv2.imdecode` targets the R/B swap of the old version, and using it here turns the table blue) | LeRobot v2.0 (joint44 + ego_view mp4) from HF `nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim`; first convert to an HDF5 cache with `gr1_convert.py` (the annotation HDF5 has no images) |
| Text | L_rich | L_rich | Offline annotations have no L_rich; the stage instruction is used | L_rich |
| Upstream reference | `openwam/dataloader/robotwin.py` | `openwam/dataloader/libero.py`, `benchmarks/libero` | `openwam/dataloader/robodojo.py`, `robodojo_contract.py` | `openwam/dataloader/robocasa_gr1.py`, `utils/gr1_kinematics.py`, `benchmarks/robocasa_gr1` |

To add a new platform: write a `PlatformSpec` in `platforms.py` and register it in `PLATFORMS`; for S2, add a camera row to `PLATFORMS` in `policies/planexec_s2/model.py`.

## Key design

**Following upstream OpenWAM** (the following is RoboTwin; for LIBERO differences see the table above):
- Images: the three cameras are tiled into a 384×320 L-shaped image, with head on top at 256×320 and the two wrist cameras below at 128×160 each. Each window is 33 rows; video takes one frame every 4 rows, 9 frames in total (3 latent frames), and the first frame is the clean current observation.
- Actions: per arm xyz + rot6d + gripper, 20-dim **absolute** end-effector poses in total. Min-max normalized to [-1, 1], with rot6d dims fixed to [-1, 1]. Placed into the 80-dim unified layout (left arm 0–9, right arm 34–43). The proprioceptive state is the first row of the window, and the actions are the last 32 rows.
- Prompt: `A video recorded from a robot's point of view executing the following instruction: <text>`.
- Inference: not autoregressive. Each call uses only the current frame and generates 9 video frames and 32 actions from noise (10 denoising steps, no CFG); all 32 actions are executed before the next call.
- Training: AdamW lr 1e-4, cosine, 5% warmup, bf16, DeepSpeed ZeRO-2, gradient checkpointing.

**Differences from upstream (intentional)**:
- Quaternions are read as **wxyz**. RoboTwin's endpose and our data are both w-first; upstream reads them as xyzw, which is only self-consistent within its own RoboTwin fine-tuning. We start from the alpha base, which was trained on correctly converted data.
- Images are decoded with PIL. Our raw data has correct color channels (consistent with the annotation start.jpg); upstream's `cv2.imdecode` is there to fix the R/B swap in the official hdf5.
- Windows slide within the g1 subtask `[start, end)`; rows past the end of the subtask are padded with the last row and masked (upstream does this only at the end of the whole episode).
- Static-window filtering (`filter_static_segments`) is not implemented.

**Following the LingBot-VA approach**:
- The sample unit is the g1 subtask; the text is `L_rich`, or, with `text_source: lcoord`, the text coordinates generated by bench `lcoord_sentence_from_report` (falling back to L_rich 10% of the time).
- Prefix images: each image is resized to 256×320 the same way as the head camera and encoded through the video branch's own VAE path into 1 clean latent frame (80 tokens), appended after the video tokens:
  - All tokens (video and action) can see the valid prefix tokens of the sample; prefix tokens see each other bidirectionally but cannot see other tokens;
  - RoPE: the frame index is placed before the observation frame (frame 0) (`-P … -1`, implemented with the conjugate of the RoPE table); the spatial position uses the head region of the L-shaped image (patch rows 0–7);
  - Timestep-0 modulation; removed before the output head, no loss, and neither the video latent shape nor the upstream loss logic is changed;
  - The whole group is dropped with probability `prefix_drop_prob` (default 0.1); when a sample is missing an image, that image is masked (via the per-sample attention mask). When no sample in the batch has a prefix, the model is exactly identical to upstream.
- Prefix images are **drawn online**: the coordinates are read from start.jpg and steer.json, drawn with a renderer plugin (bench `xsteer.primitives.canvas.load_renderer`; `renderer: null` is the default g1 renderer, or specify a file with `render(image, marks)`), and JPEG-encoded the same way as the evaluation loop. `prefix_keys` selects which renderer outputs to use (`canvas` is all elements; the default renderer also provides `box` / `trace` / `point` / `contact` as separate images) or `goal`. Pass the same renderer file at evaluation time (`evaluate.py --canvas-renderer`), and training and inference use the same images.

## Reproduction

Commands run from `learn/`; `$WORK` is the directory for weights, data, and outputs.

### 1. Upstream code

```bash
git clone https://github.com/OpenWAM-Official/OpenWAM.git third_party/OpenWAM
git -C third_party/OpenWAM checkout 66b047b
```

### 2. Environment (a separate one, apart from LingBot and the simulators)

```bash
uv venv --python 3.11 $WORK/envs/openwam
uv pip install --python $WORK/envs/openwam/bin/python torch==2.9.0 torchvision==0.24.0
uv pip install --python $WORK/envs/openwam/bin/python -e third_party/OpenWAM   # deepspeed is compiled on install; needs gcc
uv pip install --python $WORK/envs/openwam/bin/python -e "..[serve,canvas]" pytest
uv pip install --python $WORK/envs/openwam/bin/python --no-deps -e .
# If the container has no libGL, replace opencv-python with opencv-python-headless of the same version
```

Self-test (no GPU needed): `PYTHONPATH=third_party/OpenWAM pytest tests/test_planexec_openwam.py`.

### 3. Weights

```bash
hf download OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model --local-dir $WORK/models/openwam-alpha-foundation
```

About 25 GB (`checkpoint_step_154000.safetensors`, already including the VAE and umT5). Do not use `*-Sim-RoboTwin-*`: they were fine-tuned on RoboTwin, including the tasks held out for Instruct evaluation.

### 4. Data

```bash
PYTHONPATH=third_party/OpenWAM python -m xsteer_learn.methods.planexec.openwam_s1.prepare \
   --platform robotwin --run <g1 annotation run> --raw-root <demo_clean root> --output $WORK/data/openwam_g1
PYTHONPATH=third_party/OpenWAM python -m xsteer_learn.methods.planexec.openwam_s1.prepare \
   --platform libero --run <libero-g1 run> --raw-root <LIBERO raw hdf5 root> \
   --output $WORK/data/libero/openwam_g1
# GR1: convert to the cache first (only the episodes used by the annotations are written; EEF33 uses gr1_kinematics), then prepare
PYTHONPATH=third_party/OpenWAM python -m xsteer_learn.methods.planexec.openwam_s1.gr1_convert \
   --lerobot <GR00T-Teleop-Sim LeRobot root> --run <robocasa_gr1-g1 run> --output $WORK/data/robocasa_gr1/openwam_cache
PYTHONPATH=third_party/OpenWAM python -m xsteer_learn.methods.planexec.openwam_s1.prepare \
   --platform robocasa_gr1 --run <robocasa_gr1-g1 run> --raw-root $WORK/data/robocasa_gr1/openwam_cache \
   --output $WORK/data/robocasa_gr1/openwam_g1
```

The RoboTwin g1 annotation run and raw data are the same as in [step 4 of LingBot-VA](../lingbot_va/README.md#4-data). The LIBERO raw data is HF `yifengzhu-hf/LIBERO-datasets` (40 HDF5 files, `<suite>/<task>_demo.hdf5`); stages annotated `training_accepted: false` are skipped.

### 5. Training

As in upstream `scripts/train.sh`, one process per GPU; for multiple nodes, use torchrun's `--nnodes` and related arguments. Global batch = number of GPUs × `training.batch_size` × `training.gradient_accumulation_steps`.

```bash
PYTHONPATH=third_party/OpenWAM torchrun --nproc_per_node=2 -m xsteer_learn.methods.planexec.openwam_s1.train \
   dataloader=xsteer_g1 dataloader.data_dir=$WORK/data/openwam_g1 \
   training.finetune_ckpt_path=$WORK/models/openwam-alpha-foundation \
   training.output_path=$WORK/outputs/openwam/<exp> \
   training.max_steps=5000 training.num_epochs=null training.batch_size=8 \
   training.save_steps=1000 training.keep_last_k_ckpts=5
```

For the text-coordinate version add `dataloader.text_source=lcoord`; to change the renderer add `dataloader.renderer=<file.py>`; for no prefix add `dataloader.prefix_keys=[]`.

Training length follows Table 10 in the OpenWAM paper appendix: RoboTwin2.0-Clean2Random uses global batch 256 for 5 epochs (with ColorJitter); LIBERO uses global batch 256 for 10 epochs (without); RoboDojo uses global batch 256 for 60k steps (with ColorJitter); our length is still to be decided. The paper evaluates LIBERO directly with the LIBERO checkpoint.

### 6. Inference and evaluation

S1 serves in the openwam environment (the platform is read from the checkpoint); S2 and evaluation are the same as for LingBot (see [LingBot-VA inference and evaluation](../lingbot_va/README.md#inference-and-evaluation)), with S2 adding `--set platform=<platform>` and evaluate using the corresponding platform:

```bash
python scripts/serve_policy.py --policy <learn>/policies/planexec_s1 --port 8020 --set \
   executor=openwam checkpoint=<training output directory> device=cuda:0
```

For LIBERO, evaluate needs `--max-steps` (bench sets no episode limit for LIBERO; the upstream OpenWAM client uses 600).

## Verified (2026-11-27/28)

- Data: 5490 subtasks, 1955 episodes, 40 tasks, 0 skipped, 425,199 windows; sampled checks of the L-shaped image, prefix canvas, tail-window masking, lcoord text, and normalization to [-1, 1]. `tests/test_planexec_openwam.py`: 6 tests pass.
- Inference smoke test (base weights): with and without prefix, 32 finite ee actions are produced, the starting point equals the current pose, and after warm-up it takes about 1.1 s/chunk.
- Training (2 × H20, per-GPU batch 16 × accumulation 2, gradient checkpointing, default `presets/fast.env`): peak GPU memory 107 GB; loss decreases normally; checkpoint weights are 24 GB, and the full state from `save_full_states_for_resume` is 103 GB; resuming from the full state continues from the original step count and runs to completion.
- Fixed issue: the prefix time_mod / RoPE must not be truncated in place in `finalize`, because gradient checkpointing recomputes with the same state during the backward pass (see `model_patch.py`).
- Note: the progress bar, `save_steps`, `max_steps`, and checkpoint file names count micro-batches, while the learning-rate schedule counts optimizer steps (= micro-batches ÷ gradient accumulation).

- Platform support (2026-11-28): RoboTwin is consistent sample-by-sample between the old and new code (2 text sources × 13 samples, including tail windows, 0 differences), and inference pre/post-processing is consistent (max difference 2e-16). LIBERO: 4586 subtasks, 1980 episodes, 40 tasks (9 rejected, skipped), 316,849 windows; actions passed through normalization, denormalization, conversion to bench `delta_ee`, and conversion back to native commands per bench match the HDF5 with 0 error; replaying HDF5 states in simulation, `ee_pos`/`ee_ori` match the end-effector pose in the bench observation (rotation matrix difference < 0.011, position < 1 cm), and HDF5 images need to be flipped vertically.

## Not done yet

- RoboTwin closed-loop evaluation after formal training (in progress).
- The official Clean2Random recipe enables ColorJitter, which dataset `xsteer_g1` does not implement yet.
- Inference acceleration (upstream torch.compile, DiT speed caching) is not wired in; correctness first.
