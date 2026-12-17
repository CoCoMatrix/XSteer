# Iterate policy evaluation

The model stays fixed between two robot episodes. Native runs start B with the original task instruction and empty model buffers. Text appends a short summary of the same model's A. Visual warm-start fills the initial Long-WAM observation buffer with the tail of A. Persistent visual conditioning reserves four of the 13 video slots for A anchors and uses the other nine for recent B observations. Both visual conditions use the native image encoder and action head.

## Inference

Install the benchmark (`pip install -e .` at the repository root) in the model environment and install `learn/` with `python -m pip install -e .`. Keep the model stacks in separate environments. For π₀.₅ install the LeRobot PI runtime and supply the matching PaliGemma tokenizer. For Long-WAM install its inference package with the RoboTwin and RoboCasa benchmark codecs and the platform's evaluation configuration. The [checkpoint list](../configs/iterate/checkpoints.json) identifies the actual released model revisions. Download checkpoints from their authors and retain any applicable access restrictions. The two YAML files in that directory describe the real model input sizes and native sampling configuration.

Run from the Learn repository root:

```bash
python -m policies.serve_iterate --model pi05 --platform robotwin \
  --checkpoint "$PI05_CHECKPOINT" --tokenizer "$PALIGEMMA_TOKENIZER" --history records/A

python -m policies.serve_iterate --model longwam --platform robocasa365 \
  --checkpoint "$LONGWAM_CHECKPOINT" --eval-config "$LONGWAM_EVAL_CONFIG" --history records/B
```

Connect the simulator's existing Bench policy client to the loopback port (default 8000). Each policy process serves one episode at a time through the standard reset/act/observe interface. Intermediate observations inside an action chunk update the Long-WAM buffer. Each reset creates a separate history directory with control steps, robot state, RGB inputs and predicted chunks. The simulator retains actual executed controls, elapsed simulation time and the true score.

## History preparation

The evaluator's source JSON has `instruction`, `control_steps`, `final_success`, and `history.model_inputs` and `history.executed_actions` paths relative to an archive root. The executed-action NPZ contains `executed_action` and `simulation_seconds`. Do not substitute predicted actions for executed ones.

```bash
python -m policies.iterate_summary --record "$SOURCE_RECORD" --root "$ARCHIVE" \
  --output text-input --weights "$QWEN3_VL_4B" --platform robotwin --model pi05

python -m policies.iterate_visual --record "$SOURCE_RECORD" --root "$ARCHIVE" \
  --seed 10002 --condition warm --output warm-input

python -m policies.iterate_visual --record "$SOURCE_RECORD" --root "$ARCHIVE" \
  --seed 10002 --condition persistent --terminal-frame terminal.npy --output persistent-input
```

For text, restart the corresponding model server with `--text text-input/summary.json` for the matched B instance. The adapter supplies the conditioned instruction for each action and intermediate observation and preserves the simulator goal. The summarizer samples up to twelve chronological three-camera strips and their executed action intervals. For warm-start or persistent, pass `--warm-start warm-input/request.json` or `--persistent persistent-input/request.json` to the Long-WAM server. Persistent requires the actual post-action terminal frame processed by the same native encoder preprocessing as the other A frames. A last pre-action frame changes the condition.

## Environments

For an existing CUDA-enabled Python environment, install `lerobot[pi]==0.6.0` for π₀.₅. In a separate environment, install the matching Long-WAM source checkout with `python -m pip install -e "$LONGWAM_SOURCE"`. It must provide `longwam.evaluation`, `longwam.runtime.robotwin` and the RoboCasa benchmark codecs. The original Long-WAM run used LeRobot 0.4.1 and Transformers 4.49.0.
