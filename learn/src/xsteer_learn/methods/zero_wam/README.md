# Zero-WAM training and evaluation

This source package contains one training and one evaluation implementation per benchmark,
sharing one model core. Training uses one shell entry point and a resource template per benchmark.
The resume adapters require an existing training state.

| Benchmark | Mode | PPU layout | Training code |
| --- | --- | --- | --- |
| [LIBERO](benchmarks/libero/README.md) | Resume at epoch 5 | 3 x 16 | [job80.py](benchmarks/libero/code/job80.py) |
| [RoboTwin](benchmarks/robotwin/README.md) | Resume with length buckets | 5 x 8 | [job.py](benchmarks/robotwin/code/job.py) |
| [RoboDojo](benchmarks/robodojo/README.md) | Train on 34 paired tasks | 10 x 8 | [job.py](benchmarks/robodojo/code/job.py) |
| [RoboCasa365](benchmarks/robocasa365/README.md) | Train on 300 tasks | 3 x 8 | [job.py](benchmarks/robocasa365/code/job.py) |
| [RoboCasa GR1](benchmarks/robocasa_gr1/README.md) | Train on 24 tasks | 5 x 16 | [job.py](benchmarks/robocasa_gr1/code/job.py) |

## Evaluation

See the [evaluation guide](evaluation/README.md) and the [entry point index](eval_entrypoints.json).
Each adapter provides plan, run and summary commands on the XSteer policy loop of this repository.
Export the track to evaluate from `suites/<platform>/v1.0.json` with `python -m evaluation.export_suite`.
Imitate entries carry the Instruct track's instruction; the runner rejects the generic prompt.

| Benchmark | Attention window | Frames per chunk | Controls per frame | Entry point |
| --- | ---: | ---: | ---: | --- |
| [LIBERO](benchmarks/libero/eval/README.md) | 64 | 1 | 4 | [run.py](benchmarks/libero/eval/run.py) |
| [RoboTwin](benchmarks/robotwin/eval/README.md) | 64 | 2 | 16 | [run.py](benchmarks/robotwin/eval/run.py) |
| [RoboDojo](benchmarks/robodojo/eval/README.md) | 64 | 1 | 4 | [run.py](benchmarks/robodojo/eval/run.py) |
| [RoboCasa365](benchmarks/robocasa365/eval/README.md) | 16 | 1 | 4 | [run.py](benchmarks/robocasa365/eval/run.py) |
| [RoboCasa GR1](benchmarks/robocasa_gr1/eval/README.md) | 64 | 2 | 4 | [run.py](benchmarks/robocasa_gr1/eval/run.py) |

RoboTwin resets each episode from its seed, as in the public suites.

## Training setup

1. Read entrypoints.json and the benchmark README. Make a private copy of the templates outside this package. Replace all placeholders before use. Use absolute paths.
2. Set PACKAGE to the full package directory in the command. Set RUN to an isolated writable directory. For continuation runs, prepare a copy of the verified parent state there. Never point RUN at the source package.
3. Provide MODEL with the required transformer, VAE and text assets. EMPTY_TEXT_EMB points to the matching empty text embedding. RUNTIME contains ppu-deps.tar, ppu-deps.sha256 with the bare SHA-256 digest, and ffmpeg-0.6.0.whl for video staging when required. INPUT_ROOT holds external prepared inputs. Prepare paths and matching hashes in the data manifests before deployment.
4. Supply the resource pool, worker image and storage settings through a private job configuration. The distributed launcher supplies master address, port, rank and world size. Use a fresh WANDB_RUN_ID. Credentials and any external metrics relay remain outside this package.
5. Run the package integrity check with sha256sum -c SHA256SUMS from this directory. Before training, verify that the checkpoint, prompts, camera order, action statistics, sample counts and attention window match the selected adapter.

The templates require external runtime assets. No training data, model weights,
credentials, job receipts or existing tracking sessions are bundled. The core
retains the upstream team notices and software license.
