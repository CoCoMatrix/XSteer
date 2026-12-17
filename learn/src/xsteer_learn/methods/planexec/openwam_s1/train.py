"""Fine-tune OpenWAM on g1 subtasks with steering prefix images, through OpenWAM's own trainer.

Registers the "xsteer_g1" dataset (data.py), installs the prefix patches (model_patch.py),
then runs upstream scripts/train.py (Hydra + Accelerate + DeepSpeed) unchanged, with this
directory's configs/ on the Hydra search path. Launch it like upstream's train.sh, one
process per GPU; multi-node works the same way (torchrun --nnodes ...):

    torchrun --nproc_per_node=<gpus> -m xsteer_learn.methods.planexec.openwam_s1.train \
        dataloader=xsteer_g1 dataloader.data_dir=<prepare.py output> \
        training.finetune_ckpt_path=<OpenWAM-Alpha-Pretrain-Foundation-Model dir> \
        training.output_path=<out> training.max_steps=5000 training.num_epochs=null \
        training.batch_size=<per-GPU batch; global = gpus x batch x grad accum>

Every other override is upstream's (configs/train.yaml). Upstream code is not modified; the
checkout is located with --openwam-root or OPENWAM_ROOT
(default: learn/third_party/OpenWAM).
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

UPSTREAM_COMMIT = "66b047b"
DEFAULT_ROOT = Path(__file__).resolve().parents[5] / "third_party" / "OpenWAM"
CONFIGS = Path(__file__).resolve().parent / "configs"


def main():
    args = sys.argv[1:]
    root = Path(os.environ.get("OPENWAM_ROOT", DEFAULT_ROOT))
    if args and args[0].startswith("--openwam-root="):
        root = Path(args.pop(0).split("=", 1)[1])
    sys.path.insert(0, str(root))

    from . import data  # noqa: F401  (registers "xsteer_g1")
    from .model_patch import install

    install()
    sys.argv = [
        str(root / "scripts" / "train.py"),
        f"hydra.searchpath=[file://{CONFIGS}]",
        *args,
    ]
    runpy.run_path(str(root / "scripts" / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
