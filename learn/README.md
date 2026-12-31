# XSteer Learn

Methods for [XSteer Bench](../README.md): the policies we evaluate
(executors, planners, frontier models acting directly), how to train them, and the loop that runs
them on the benchmark.

| Directory | Contents |
|---|---|
| repository root (package `xsteer`) | environments, evaluation suites, training-data annotations, interfaces, scoring |
| `learn/` (package `xsteer_learn`, this one) | training and inference of methods, system composition, evaluation scripts |

`xsteer_learn` depends on `xsteer`; `xsteer` does not depend on `xsteer_learn`. Interfaces (`S1Policy`, `S2Planner`,
`SteerCommand`) and scoring (pair-solved, Wilson intervals) come straight from bench.

## What is here

| Method | Track | Where |
|---|---|---|
| π0.5 (OpenPI JAX) trained with subtask text, task text + canvas, or task text only | Instruct | [methods/pi05_openpi](src/xsteer_learn/methods/pi05_openpi/README.md), [policies/pi05_openpi](policies/pi05_openpi) |
| Planner (S2, a VLM) + executor (S1: LingBot-VA or OpenWAM) | Instruct | [methods/planexec](src/xsteer_learn/methods/planexec/README.md), [policies/planexec_s1](policies/planexec_s1), [policies/planexec_s2](policies/planexec_s2) |
| SimpleICL (demo video in context, Wan2.2 video + action experts) fine-tuned per platform | Imitate, Instruct | [methods/simpleicl](src/xsteer_learn/methods/simpleicl/README.md), [policies/simpleicl](policies/simpleicl) |
| [Zero-WAM](https://github.com/robbyant-research/Zero-WAM) training and evaluation: the model core (Apache-2.0, upstream notices kept) and one training and one evaluation adapter per platform | Imitate | [methods/zero_wam](src/xsteer_learn/methods/zero_wam/README.md) |
| Public π0.5 (LeRobot) and VPP2 baselines | Instruct | [policies/](policies/README.md) |
| Iterate adapters: frozen policies given their own past failures | Iterate | [docs/iterate.md](docs/iterate.md) |
| Real-robot example: π0.5 on a dual-arm Piper, from recorded data to closed-loop control | — | [examples/real_robot](examples/real_robot/README.md) |

## A system = planner + executor

Every system has this shape, so one evaluation loop runs them all:

| Kind | Planner (S2) | Executor (S1) |
|---|---|---|
| End-to-end model | `PassThrough`: forwards the task sentence or demonstration as is | a VLA / WAM policy |
| Planner + executor | a VLM, an oracle or a scripted planner | an executor that reads a canvas or subtask text |
| Frontier model acting directly | `PassThrough` | a frontier-model agent |

**Executors declare which inputs they accept**: text, canvas and reference slots. A planner may
only send declared slots; anything else is an error. The three tracks differ only in what the
planner sees:

| Track | Planner sees |
|---|---|
| Instruct | the task sentence |
| Imitate | a demonstration from another scene |
| Iterate | its own earlier failures (four conditions: true, blind, placebo, mismatched) |

## Quick start

```bash
uv sync --extra dev            # run in learn/; installs xsteer from the repository root (editable)
uv run pytest -q               # no simulator needed

# 1. Serve a model from its own environment
python scripts/serve.py <package.module:Class> --kwargs '{"checkpoint": "..."}' --port 8000

# 2. Evaluate from the platform's simulator environment (install learn/ there too:
#    pip install -e learn/ from the repository root)
python scripts/evaluate.py --platform robotwin --system configs/systems/example.yaml \
    --track instruct --split spatial --seeds 2 --out runs/example.jsonl

# 3. Summarize
python scripts/report.py runs/*.jsonl
```

A system config (`configs/systems/example.yaml`) gives the planner and executor each either a
`target` (a Python object built inside the evaluation process) or a `url` (a model served
separately).

Policies under `policies/` can also run through bench's unified policy interface without this
loop: start `scripts/serve_policy.py --policy learn/policies/<name>` and run
`scripts/evaluate.py --s1 <host>:<port>` from the repository root (see
[policies/README.md](policies/README.md)).

## Layout

```
src/xsteer_learn/
  system.py     System (planner + executor + query interval), PassThrough, building from config
  loop.py       how one episode runs; run_instruct / run_imitate / run_iterate
  remote.py     model server and client (websocket + msgpack); each model runs in its own env
  results.py    result records (bench EpisodeResult plus grouping fields) and summary tables
  methods/      pi05_openpi, planexec: training, data conversion, inference
scripts/        evaluate.py, serve.py, report.py, pi05/train.sh
configs/        one YAML per experiment: systems/, pi05_openpi/, pi05_real/, iterate/
policies/       policies behind bench's unified evaluation interface
examples/       real_robot/: the end-to-end real-robot workflow
results/        iterate/: released Iterate results and the script that summarizes them
docs/           iterate.md
tests/          the loop and servers, tested against a fake platform without a simulator
```

## Adding a method

1. **Write a class.** An executor implements `capabilities`, `reset()` and `act(obs, command)`; a
   planner implements `reset(task_context)` and `plan(obs, history)` (see bench's
   `xsteer/interface/policy.py`). Put it in `src/xsteer_learn/methods/<name>/`; if its
   dependencies are heavy, add an `env/` directory describing the installation.
2. **Serve it** from its own environment with `scripts/serve.py`.
3. **Add a config** under `configs/systems/` and run `scripts/evaluate.py`.

## Conventions

- One experiment, one config file. Result records carry the system, the learn commit and the
  run id.
- The loop's rules (when to query, bandwidth, success) are the same for every system.
- Pull requests must pass CI (`ruff check`, `ruff format --check`, `pytest`).
