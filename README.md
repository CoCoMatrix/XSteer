<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/xsteer-dark.svg">
    <img src="docs/assets/xsteer.svg" width="240" alt="XSteer">
  </picture>
</h1>
<p align="center"><em>A Benchmark for Robot Policy Steerability</em></p>

<p align="center">
  <a href="https://xsteerbench.github.io/"><img src="docs/assets/badges/project.svg" alt="XSteer project page"></a>
  <a href="https://huggingface.co/datasets/COCOMatrix/XSteer"><img src="docs/assets/badges/dataset.svg" alt="Hugging Face dataset"></a>
  <br>
  <a href="#quick-start"><img src="docs/assets/badges/start.svg" alt="Quick Start"></a>
  <a href="#evaluate-your-policy"><img src="docs/assets/badges/evaluate.svg" alt="Evaluate Your Policy"></a>
  <a href="#baselines"><img src="docs/assets/badges/baselines.svg" alt="Model Baselines"></a>
</p>
<p align="center">
  <a href="pyproject.toml"><img src="docs/assets/badges/python.svg" alt="Python 3.10+"></a>
  <a href="#platforms"><img src="docs/assets/badges/platforms.svg" alt="10 platforms"></a>
  <a href="#what-is-steerability"><img src="docs/assets/badges/tracks.svg" alt="3 tracks"></a>
  <a href="LICENSE"><img src="docs/assets/badges/license.svg" alt="Apache 2.0 license"></a>
</p>

**XSteer** measures how reliably people can guide a robot policy through language,
demonstrations, and feedback. It spans ten simulation platforms, from single-arm tabletop
tasks to whole-body humanoid manipulation.

## What is Steerability?

Imagine two identical cups and one coaster. A robot that always picks the left cup can
put a cup on the coaster. But what happens when you ask for the **right** cup?

**Steerability** is the ability to change behavior in response to guidance.
XSteer tests three ways a robot can use that guidance.

<table>
  <tr>
    <td width="50%"><img src="docs/assets/instruct.gif" width="100%" alt="Astribot opens the microwave, puts a bowl inside, and closes the door"></td>
    <td><strong><a href="docs/specs/instruct.md">Instruct</a> · Tell the robot what to do</strong><br><br>“Put the bowl in the microwave.” Astribot S1 follows a sequence of instructions and visual cues to open the door, place the bowl inside, and close it.</td>
  </tr>
  <tr>
    <td><img src="docs/assets/imitate.gif" width="100%" alt="A human puts a bowl in a sink, then a simulated robot repeats the task in a different kitchen"></td>
    <td><strong><a href="docs/specs/imitate.md">Imitate</a> · Show the robot how</strong><br><br>A person moves a bowl from the counter into the sink. With only the video as a cue, the RoboCasa365 robot must find the bowl and sink in a different kitchen.</td>
  </tr>
  <tr>
    <td><img src="docs/assets/iterate.gif" width="100%" alt="Illustrated retry sequence from a slipped grasp to a second attempt using the mug handle"></td>
    <td><strong><a href="docs/specs/iterate.md">Iterate</a> · Let the robot try again</strong><br><br>In this illustration, a mug slips from the gripper. On the next attempt, the robot uses that experience to grasp the handle. Its model weights stay fixed.</td>
  </tr>
</table>

## News

- [x] 🎉 **XSteer Annotate** is open source! Explore [sub-stage instructions, target boxes, and trajectories on Hugging Face](https://huggingface.co/datasets/COCOMatrix/XSteer).
- [ ] 🚀 **XSteer Bench** is coming next. We’ll release simulation environments, evaluation suites, and baselines in stages.

## Benchmark Overview

<p align="center">
  <img src="docs/assets/overview.png" width="100%" alt="XSteer covers over 2,000 tasks across Instruct, Imitate, and Iterate, with robot arms and humanoids on the left and grippers and dexterous hands on the right.">
</p>

How much harder is it to follow a specific cue than to complete the original task?
The **Standard** suite provides the reference success rate for each original task.
[Instruct](docs/instruct_design.md) changes one aspect of a familiar task at a time.

| Instruct split | What changes | Example |
|---|---|---|
| Semantic | Object vocabulary | Identify an object by a name absent from the training instructions. |
| Spatial | Relative position | Choose the left cup from two identical cups. |
| Rebind | Object and destination pairing | Put a familiar object in a different container. |
| Motion | How to move | Use the specified hand or approach the object from a particular side. |
| Composition | Order of subtasks | Press the stapler before placing the phone in its stand. |

[Imitate](docs/specs/imitate.md) uses robot or human-hand videos to specify the target,
motion, or sequence. [Iterate](docs/task_cards/iterate.md) tests **28 tasks across 140 instances**.
The scene layout changes on the second attempt. We compare retries with and without access
to the first attempt’s record.

### Platforms

Follow each platform link for setup instructions, or browse the
[illustrated task cards](docs/task_cards/README.md) for scene images and success criteria.
We’re releasing evaluation suites in stages.

| Platform | Robot and control | Simulator | Example task |
|---|---|---|---|
| [LIBERO](platforms/libero/README.md) | Panda · single arm | MuJoCo | Put the soup in the basket before the butter. |
| [ManiSkill3](platforms/maniskill3/README.md) | Panda · wrist camera | SAPIEN 3 | Lift the red cube, set it down, then push the blue cube to the target. |
| [RoboLab](platforms/robolab/README.md) | DROID Franka · parallel gripper | Isaac Lab | Put the banana in the bowl and the puzzle cube in the grey bin. |
| [RoboTwin 2.0](platforms/robotwin/README.md) | Aloha AgileX · dual arm | SAPIEN | Place the left cup on the coaster and leave the other cup off it. |
| [RoboDojo](platforms/robodojo/README.md) | ARX X5 · dual arm | Isaac Sim | Pour liquid into a cup, then discard the bottle. |
| [DexSuite](platforms/dexsuite/README.md) | Franka · UMI gripper or Allegro hand | Genesis | Lift a cube to a high marker, then push it to a low marker. |
| [DexJoCo](platforms/dexjoco/README.md) | Bimanual dexterous hands | MuJoCo | Hold a tablet and enter the code 1–3–2. |
| [RoboCasa365](platforms/robocasa365/README.md) | PandaOmron · mobile arm | MuJoCo | Open a drawer, open the upper cabinet, then close the drawer. |
| [RoboCasa GR1 Tabletop](platforms/robocasa_gr1/README.md) | GR1 · upper body and dexterous hands | MuJoCo | Put the cup and can in a drawer in order, then close it. |
| [HumanoidDojo](platforms/humanoiddojo/README.md) | Unitree G1 · whole body with Dex3 or Wuji hands | MuJoCo + Isaac Sim | Put a bowl in the sink, then take a cup to the coffee table. |
| … | … | … | … |

## Quick Start

### 1. Install the core package

Use Python 3.10 or newer. You can inspect tasks and test the policy interface without a GPU,
a simulator, or model weights. Run all commands from the repository root.

```bash
git clone https://github.com/CoCoMatrix/XSteer.git
cd XSteer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,serve,assets,canvas]"
python -m pytest -q tests/test_policy_eval.py
```

### 2. Inspect a pair of Instruct tasks

In this [RoboTwin scene](docs/task_cards/robotwin.md#1-put-the-left-empty-cup-on-the-coaster),
two identical cups sit on opposite sides of a coaster. Only one word changes between
the two instructions, from **left** to **right**.

```bash
python - <<'PY'
from xsteer.evaluate import evaluated_entries, load_suite

suite = load_suite("robotwin", "instruct")
print(f"{len(evaluated_entries(suite))} entries in the formal evaluation")
for entry in suite.entries:
    if entry.entry_id in {"RT-SPA-001", "RT-SPA-001-B"}:
        print(entry.entry_id, entry.instruction)
PY
```

You should see **30** evaluation entries and two instructions, one for each cup.
The formal run uses `RT-SPA-001`. To run both variants during development, use
`--suite dev --entry RT-SPA-001 RT-SPA-001-B`.

### 3. Run one episode in RoboTwin

Use a Linux machine with an NVIDIA driver, Vulkan, Git, `uv`, and `unzip`.
The [RoboTwin installer](platforms/robotwin/env/README.md) creates a separate environment
and downloads the pinned simulator assets. Choose a new installation directory.

```bash
RT_HOME="$HOME/xsteer-envs/robotwin"
bash platforms/robotwin/env/install.sh "$RT_HOME"
export ROBOTWIN_ROOT="$RT_HOME/src/RoboTwin"
export ROBOTWIN_PYTHON="$RT_HOME/robotwin/bin/python"
export XSTEER_DATA="$HOME/xsteer-data"
export XSTEER_OUTPUT="$HOME/xsteer-output"
uv pip install --python "$ROBOTWIN_PYTHON" -e ".[serve,assets]"
```

Keep these variables set in the simulator terminal. The wrapper uses the NVIDIA Vulkan
ICD at `/usr/share/vulkan/icd.d/nvidia_icd.json`. Set `VK_ICD_FILENAMES` if yours differs.

```bash
platforms/robotwin/env/run_instruct.sh scripts/evaluate.py \
  --platform robotwin --suite instruct --entry RT-SPA-001 --seeds 1 \
  --s1-policy demo --run-id cup-smoke
platforms/robotwin/env/run_instruct.sh scripts/report.py \
  --platform robotwin --suite instruct cup-smoke
```

The [demo policy](policies/demo/model.py) holds the arms still. A zero success rate is expected.
A completed episode in `$XSTEER_OUTPUT/runs/cup-smoke/results.jsonl` confirms that reset,
action execution, scoring, and logging worked.

## Evaluate Your Policy

### Connect your model

In a separate terminal on the same host, activate your model environment and install
`python -m pip install -e ".[serve]"`. Start from the reference adapter.

```bash
cp -R policies/demo policies/my_policy
```

Edit [`model.py`](policies/demo/model.py) and [`deploy.yml`](policies/demo/deploy.yml) in your copy.

1. Load weights in `Model.__init__(config)`. The config comes from `deploy.yml`.
2. Clear episode history in `reset(seed)` and seed any sampling logic.
3. Implement `act(obs)`. Read `obs["images"]`, `obs["state"]`, and `obs["instruction"]`.
   Return a list of action dictionaries, one per control step. RoboTwin uses joint commands.
   See the [policy interface](xsteer/interface/policy_eval.py) for action fields and dimensions.

Start the WebSocket server and leave it running.

```bash
python scripts/serve_policy.py --policy my_policy --host 127.0.0.1 --port 8000
```

### Run the suite and compare with the original tasks

Back in the simulator terminal, run Instruct and Standard with the same policy.
For a short trial, add `--entry RT-SPA-001 --seeds 1` to the Instruct command and use a
separate run ID. Add `--video` to record episodes if FFmpeg is installed.

```bash
platforms/robotwin/env/run_instruct.sh scripts/evaluate.py \
  --platform robotwin --suite instruct --s1 127.0.0.1:8000 --run-id my-instruct
platforms/robotwin/env/run_instruct.sh scripts/evaluate.py \
  --platform robotwin --suite standard --s1 127.0.0.1:8000 --run-id my-standard
platforms/robotwin/env/run_instruct.sh scripts/report.py \
  --platform robotwin --suite instruct my-instruct --standard my-standard
```

The report compares each variant with its original task at the task level. To resume an
interrupted run, repeat the same command. Completed entry–seed pairs are skipped.
Use a new run ID when changing the model, suite, or evaluation limits.

### Choose another track

Each of the five evaluation platforms has one frozen [`v1.0.json`](suites/robotwin/v1.0.json) with a list per track.
Use `--suite instruct` or `--suite standard` as above, or choose another source of guidance.

- **Imitate** — use `--suite imitate` for robot videos or `--suite imitate_human` for human hands.
  Install `python -m pip install -e ".[assets]"` in the model environment. In your adapter, call
  [`xsteer.assets.resolve(obs["demo"]["uri"])`](xsteer/assets.py) to download the video on demand
  and get its local path.
- **Iterate** — run `python scripts/iterate.py --list` to inspect the 140 instances on RoboTwin
  and RoboCasa365. Follow the [paired-attempt protocol](docs/specs/iterate.md) to prepare inputs
  and run the second attempt.

See the [evaluation guide](docs/evaluation.md) for observation formats, action chunking,
and planner integration.

## Baselines

| Method | Start here |
|---|---|
| π0.5 and VPP2 | [Run pretrained policies](learn/policies/README.md) or [fine-tune π0.5](learn/src/xsteer_learn/methods/pi05_openpi/README.md) with text or visual cues. |
| Planner + executor | [Connect a vision-language planner](learn/src/xsteer_learn/methods/planexec/README.md) to LingBot-VA or OpenWAM. |
| SimpleICL | [Condition a policy on a demonstration video](learn/src/xsteer_learn/methods/simpleicl/README.md). |
| Zero-WAM | [Train and evaluate with platform-specific adapters](learn/src/xsteer_learn/methods/zero_wam/README.md). |
| Iterate | [Give a frozen policy its previous attempt](learn/docs/iterate.md) and compare against control conditions. |

See [XSteer Learn](learn/README.md) for training recipes and a [dual-arm Piper example](learn/examples/real_robot/README.md).

## Data

[COCOMatrix/XSteer](https://huggingface.co/datasets/COCOMatrix/XSteer) hosts steering annotations
and demonstration videos. For offline evaluation, point `XSTEER_ASSETS_DIR` at a local copy of
the dataset. Set `XSTEER_ASSETS_REVISION` to pin a Hugging Face revision.

## Contributing

Start with the [task design guide](docs/specs/tasks.md) or [add a platform](docs/contributing.md)
using the [platform template](platforms/_template). Keep evaluation seeds separate from training
data and demonstrations. Changes to frozen suites require a new version.

## Citation

If you find XSteer useful, please cite our technical report ([PDF](https://xsteerbench.github.io/XSteer_Paper.pdf)):

```bibtex
@techreport{xu2026xsteer,
  title       = {{XSteer}: A Benchmark for Robot Policy Steerability},
  author      = {Xu, He-Yang and Sheng, Pingyue and Qin, Xinyao and Zhao, Yujie and Fang, Jiaxin and Chen, Ruoqu and Zhang, Chenyu and Lu, Yidan and Xie, Yuxiang and Zhang, Wenbo and Jia, Mingyuan and Xue, Feiyang and Liu, Jiajun and Cai, Lvpan and Li, Yiduo and Liu, Jiyuan and Ye, Baijun and Jing, Junqi and Cong, Xiaoyan and Wang, Yuyang and Li, Qiwei and Xue, Tianfan and Luo, Ping and Wei, Xiu-Shen and Sui, Wei and Liu, Weiyu and Zou, Xueyan and Gu, Jiayuan and Zhao, Hang and Wan, Weikang and Gao, Yuxiang and Xu, Mengdi},
  institution = {COCO Matrix},
  type        = {Technical Report},
  year        = {2026},
  url         = {https://xsteerbench.github.io/}
}
```

## License

XSteer code is licensed under the [Apache License 2.0](LICENSE).
Third-party code, datasets, simulator assets, and model weights retain their respective licenses.
