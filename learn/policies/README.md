# Policies

Each directory here is one policy behind [the benchmark's unified evaluation interface](../../docs/evaluation.md): `model.py` defines `Model` (a subclass of bench's `xsteer.interface.policy_eval.PolicyModel`) and `deploy.yml` holds its weights and inference settings.

| Directory | Model | Platforms |
|---|---|---|
| [vpp2/](vpp2) | VPP2 joint Video + Action2B, 100k steps | RoboDojo |
| [pi05_lerobot/](pi05_lerobot) | Public π0.5 weights in LeRobot format | LIBERO, RoboTwin, RoboCasa365 (GR1: environment check only) |
| [pi05_openpi/](pi05_openpi) | Our OpenPI JAX π0.5 v2: subtask text, or task text + canvas ([training](../src/xsteer_learn/methods/pi05_openpi/README.md)) | All five simulation platforms |
| [planexec_s1/](planexec_s1), [planexec_s2/](planexec_s2) | Planner (S2) + executor (S1) baseline: a VLM planner and LingBot-VA / OpenWAM executors ([method](../src/xsteer_learn/methods/planexec/README.md)) | RoboTwin, LIBERO |
| [simpleicl/](simpleicl) | SimpleICL fine-tuned per platform; demo video in context ([training](../src/xsteer_learn/methods/simpleicl/README.md)) | LIBERO, RoboTwin, RoboCasa365 |
| [longwam_native/](longwam_native) and `serve_iterate.py`, `iterate_*.py`, `native_history.py` | Iterate-track adapters ([Iterate](../docs/iterate.md)) | RoboTwin, RoboCasa365 |

Serving and evaluation live in bench: start a policy with bench's `scripts/serve_policy.py` and evaluate with bench's `scripts/evaluate.py`, passing this directory with `--policy`. No bench change is needed. To add a model, copy bench's `policies/demo/` here and edit `model.py` and `deploy.yml`.

`deploy.yml` paths are placeholders (`<path/to/...>`): set them in the file or override at launch with `--set KEY=VALUE`. Below, `$BENCH` is the repository root and `$LEARN` is `$BENCH/learn`.

## VPP2 (RoboDojo)

Wraps the VPP2 joint Video + Action2B 100k weights with the official inference settings: 10 Euler steps, shift 1, seed 1, predict 32 steps and execute 24. It uses RoboDojo's `ee` control mode and hands the 16-value action to RoboDojo's native IK unchanged. It needs every frame, so `observe_every_step = True`.

| Item | Notes |
|---|---|
| Weights | `joint2b_s100000`, plus `Wan2.1-I2V-14B-480P` in the same directory |
| Code | the VPP2 source tree (`vpp2_src` in `deploy.yml`) |
| Python | torch 2.9.1 + cu128, transformers 4.49.0, numpy 1.26.4 (upstream uses torch 2.11 + cu130) |
| GPU | one 72 GB GPU per server. `construct_on_device: true` builds the model on the GPU: in fp32 the 14B DiT would not fit in 62 GB of host RAM |
| Speed | about 0.72 s per inference; an episode takes 1.5–10 min with three simulations sharing one machine |

```bash
# Model machine, in $BENCH (the port opens once the model is loaded)
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 python scripts/serve_policy.py \
  --policy $LEARN/policies/vpp2 --port 8000 \
  --set vpp2_src=<path/to/vpp2>/src checkpoint_path=<...>/action.pt \
        dataset_stats_path=<...>/dataset_stats.json wan_model_dir=<...>/Wan2.1-I2V-14B-480P

# Simulation machine (RoboDojo's Isaac environment, in the RoboDojo source root)
python $BENCH/scripts/evaluate.py --platform robodojo --s1 <model-host>:8000 \
  --native-task stack_blocks --seeds 1 --video --run-id vpp2-native
python $BENCH/scripts/evaluate.py --platform robodojo --s1 <model-host>:8000 \
  --entry robodojo-semantic-classify-objects-a robodojo-semantic-classify-objects-b \
  --seeds 2 --video --run-id vpp2-semantic-classify
```

## π0.5 (public LeRobot weights)

`robot` names the platform the weights were trained on; it decides how observations and actions are converted.

| `robot` | Weights | Notes |
|---|---|---|
| `libero` | `lerobot/pi05_libero_finetuned` (v0.4.4) | images are flipped to the training orientation |
| `robotwin` | `Myungkyu/pi05_robotwin_vanilla_b128_60k` | joints of both arms |
| `robocasa365` | `lerobot/pi05_robocasa` | actions in the raw arm-then-base order, which differs from the official dataset order; aligned through the weights' normalization statistics |
| `gr1_untrained` | any | no public GR1 weights: checks that the environment runs, never succeeds |

The PaliGemma tokenizer is the `tokenizer/` directory of `DAVIAN-Robotics/pi05-robocasa-H50` (`google/paligemma-3b-pt-224` is gated). Environment: lerobot 0.6.0, torch 2.11 + cu130. About 0.08 s per inference.

```bash
# Model environment, in $BENCH
PYTHONPATH=$PWD python scripts/serve_policy.py --policy $LEARN/policies/pi05_lerobot --port 8002 \
  --set robot=robocasa365 checkpoint_path=<path/to/pi05_robocasa> tokenizer_path=<path/to/tokenizer>
# Simulation environment
python $BENCH/scripts/evaluate.py --platform robocasa365 --s1 <host>:8002 --system pi05-robocasa \
  --seeds 1 --max-steps 900 --video --run-id pi05-robocasa
```

## Smoke runs (2026-11-25/26)

Each platform's dev suite, one seed per entry, to check environments, the interface and scoring. **These are not scores.**

| Platform | Weights | Entries | Successes | Per split | Native tasks |
|---|---|---|---|---|---|
| RoboDojo | VPP2 100k | 44 | 0 | Spatial: 6 finish the original task from the wrong side or in the wrong order | stack_blocks seed 0 succeeds |
| RoboDojo | π0.5 trained on RoboDojo, step 24999 (wrapper not in this repo) | 44 | 0 | Spatial: 3 finish the original task from the wrong side or in the wrong order | — |
| LIBERO | π0.5 LIBERO | 53 | 13 | Sem 4/14, Spa 5/14, Reb 2/7, Mot 2/6, Comp 0/12 | 4/4 |
| RoboTwin | π0.5 RoboTwin | 43 | 8 | Sem 4/6, Spa 2/8, Reb 2/10, Mot 0/11, Comp 0/8 | not supported by the adapter |
| RoboCasa365 | π0.5 RoboCasa | 52 | 18 | Sem 5/10, Spa 4/12, Reb 5/10, Mot 3/5, Comp 0/10, Novel 1/5 | 7/12 |
| RoboCasa GR1 | π0.5, not trained on GR1 | 60 | 0 | all 0: only shows reset, stepping, rendering and scoring work | — |

- Every entry has a result, with no leftover errors, and every video's length matches its step count. Step limits: native limits on RoboDojo and RoboTwin; 800 on LIBERO; 900 / 1500 / 2250 on RoboCasa365 (by task length); 400 on GR1.
- Scoring separates A from B: pairs where exactly one side succeeds: LIBERO 10, RoboTwin 4, RoboCasa365 6; both sides succeed only in 4 RoboCasa365 pairs.
- No real policy has yet succeeded on a RoboDojo Instruct entry, and Composition is 0 on every platform; these runs cannot tell environment problems from task difficulty.
- Known environment issues: RoboTwin renders are noisy (SAPIEN's bundled OIDN 2.0.1 does not support the RTX PRO 5000); RoboTwin occasionally hangs fetching images when many run in parallel; rerunning helps.
