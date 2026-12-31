# Zero-WAM evaluation

Each benchmark has one CLI in `benchmarks/<benchmark>/eval/run.py`. Use a separate plan and output directory for each suite, level, checkpoint and demonstration source. The runner uses the XSteer policy loop of this repository (`xsteer.interface.policy_eval`) and the bundled Zero-WAM ICL model. Training and evaluation share the core, with no changes to the training launchers.

## Prepare private inputs

- Set `PYTHONPATH` to the XSteer repository root in the simulator environment. Install its platform dependencies and provide the simulator assets required by that checkout. Use the simulator Python interpreter for the CLI.
- Set `POLICY_PYTHON` to a Python interpreter with the Zero-WAM inference dependencies. See [requirements](../core/repo/requirements.txt). Also install PyAV and imageio-ffmpeg. The worker uses PyTorch SDPA with the original ICL mask predicate. FlashAttention is optional on this path. Expose one compatible accelerator per process. The worker uses the PyTorch CUDA interface, including on compatible accelerator runtimes.
- Set `BASE` to the directory holding `vae/`, `tokenizer/` and `text_encoder/`. Supply `TRANSFORMER` as the exported transformer folder containing config.json and its weights. A distributed training state must be exported first. Supply the matching `STATS` file and `EMPTY` negative embedding. The latter never supplies the task instruction.
- Keep plans, videos, checkpoints and scores outside the source tree. Workers share a POSIX results directory that supports atomic hard links. Stage large immutable dependencies locally when possible. Run in a private environment with trusted assets only.
- Use `SUITE` for one track of the frozen platform suite and `DEMOS` for a single level directory. The runner reads a standalone suite file, so export the track once from the release file, e.g. `python -m evaluation.export_suite $XSTEER/suites/robotwin/v1.0.json imitate_human $SUITE` (Standard: track `standard`). Imitate entries carry the Instruct track's instruction. The default visual source is human. Use `--source robot` with a separate robot demonstration directory and plan for an ablation. Source labels are declarations. Inspect the actual demonstrations for task and level agreement.

## Plan and run

From the package root, set the private paths above, then run the following example.

```sh
ENTRY=benchmarks/libero/eval/run.py
python "$ENTRY" plan --suite "$SUITE" --level L0 --demos "$DEMOS" --plan "$PLAN"
python "$ENTRY" run --suite "$SUITE" --plan "$PLAN" --demos "$DEMOS" \
  --base "$BASE" --transformer "$TRANSFORMER" --stats "$STATS" --empty "$EMPTY" \
  --output "$OUTPUT" --policy-python "$POLICY_PYTHON" --rank 0 --world-size 1
python "$ENTRY" summary --plan "$PLAN" --output "$OUTPUT"
```

RoboTwin resets each episode from its seed, as in the public suites. Each worker takes every Nth episode starting at its rank. Use distinct zero-based ranks with the same world size. Finish or stop existing workers before changing the sharding. The parent and child exchange only RGB arrays, instructions, demo references, control chunks and audit metadata through local pipes.

## Task selection

| Level | Entries | Default video file |
| --- | --- | --- |
| standard | All registered Standard entries in the supplied executable suite | `<task>.mp4` |
| L0 | Target from spatial and rebind, Manner from motion, Sequence from composition | `<entry_id>.mp4` |
| L1, L2, L3 | Target only, one plan per level | `<entry_id>.mp4` |

Use the suite's `eval_seeds` and step limits. Entries without evaluation seeds are skipped. The runner never invents seeds or chooses a generic replacement instruction. Variants require the exact suite text. For native Standard tasks without a fixed string, the simulator supplies the instruction at reset. A frozen binding can supply the text when the simulator has none. When both exist, they must agree.

To evaluate the **deduplicated Standard parents** of Target and Manner, use the executable Standard suite and pass the variant suite separately. This also records the variant IDs under each parent in the plan. An overlapping parent counts once overall and once in each applicable split. Sequence has no single parent in this protocol.

```sh
python "$ENTRY" plan --level standard --suite "$STANDARD_SUITE" --variants "$SUITE" \
  --demos "$STANDARD_DEMOS" --plan "$STANDARD_PLAN"
```

Then use the run command above with the Standard paths. Without `--variants`, Standard includes all registered parents. For an explicit subset, pass `--entries` with a JSON array of entry IDs instead. For non-default filenames, `--bindings` takes a JSON object keyed by exactly the selected entry IDs. Each value is an object with a relative `video` path and optional `sha256` and `instruction`. Keep these files private. Pin the matching layouts independently before loading any RoboTwin snapshots.

## Validation and results

The runner records hashes for the plan, suite, code, model assets, stats and negative embedding. The first action records the actual instruction, embedding and latent hashes, camera order, observation hashes and sampling parameters. Both positive text branches receive the same embedding. The original ICL sampler denormalizes exactly once. Single-frame models cache their observed prefix before generating actions. Two-frame models skip the initial conditioning frame.

Each completed episode writes `episodes/<entry_id>/<seed>.json` with the native success flag, rubric, step count and input audit. Re-running a matching plan skips verified results. Changed inputs or conflicting results raise errors. The summary reports successes divided by scored episodes, plus planned, pending and unstable counts. No missing result is scored as a failure. Standard split scores are parent success rates. The runner does not infer a steering ratio or pair-solved score from those rates.

## Local checks

```sh
python -B -m unittest evaluation.test_eval
python -B -m evaluation.smoke
```

The first command checks action layouts, input rejection, transport and aggregation with synthetic fixtures. The second runs two chunks per benchmark through a small randomly initialized ICL transformer on CPU with synthetic latents. It needs the model dependencies. Neither test measures policy accuracy. Before a large run, verify a real episode, its input audit and the simulator rubric on the intended runtime.
