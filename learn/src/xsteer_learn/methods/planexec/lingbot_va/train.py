"""Post-train LingBot-VA on g1 subtask samples with steering images in the prefix.

Reuses upstream wan_va/train.py (Trainer: FSDP, optimizer, flow-matching noise, losses,
checkpointing) unchanged; swaps in G1PrefixLatentDataset, adds the prefix to the model input
and patches the model's forward_train (model_patch.py).

    torchrun --nproc_per_node=2 -m xsteer_learn.methods.planexec.lingbot_va.train \
        --model /path/to/lingbot-va-base \
        --data /path/to/converted --save-root /path/to/out [--prefix-keys overlay] ...
"""

from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

# Upstream lingbot-va, cloned at UPSTREAM_COMMIT into learn/third_party/ (README).
UPSTREAM_COMMIT = "7c6ffa9"
DEFAULT_LINGBOT_ROOT = Path(__file__).resolve().parents[5] / "third_party" / "lingbot-va"


def import_upstream(lingbot_root):
    """Import upstream wan_va/train.py the way it imports itself (wan_va/ on sys.path)."""
    wan_va = str(Path(lingbot_root) / "wan_va")
    sys.path.insert(0, wan_va)
    from .dataset import G1PrefixLatentDataset

    # Upstream `dataset` pulls in lerobot, which this pipeline does not use.
    stub = types.ModuleType("dataset")
    stub.MultiLatentLeRobotDataset = G1PrefixLatentDataset
    sys.modules["dataset"] = stub
    # model.py imports flash-attn (flash_attn_interface, else flash_attn) at module level;
    # training uses flex attention only. Stub the name other libraries do not probe.
    import importlib.util

    if not (
        importlib.util.find_spec("flash_attn_interface") or importlib.util.find_spec("flash_attn")
    ):
        fa = types.ModuleType("flash_attn_interface")

        def flash_attn_func(*args, **kwargs):
            raise RuntimeError("flash-attn is not installed; use attn_mode flex or torch")

        fa.flash_attn_func = flash_attn_func
        sys.modules["flash_attn_interface"] = fa
    import modules.model as model_module  # noqa: E402
    import train as upstream  # noqa: E402

    from .model_patch import install, prefix_grid_id

    install(model_module)
    upstream.MultiLatentLeRobotDataset = G1PrefixLatentDataset
    return upstream, prefix_grid_id


def build_trainer_class(upstream, prefix_grid_id):
    import torch

    class PrefixTrainer(upstream.Trainer):
        @torch.no_grad()
        def _prepare_input_dict(self, batch_dict):
            input_dict = super()._prepare_input_dict(batch_dict)
            prefix = batch_dict["prefix_latents"]  # B C P h w
            B, _, P, h, w = prefix.shape
            # head camera rows sit below the wrist strip in the T-shape latent
            h_offset = (batch_dict["latents"].shape[-2] - h) // self.patch_size[1]
            grid = prefix_grid_id(P, h, w, h_offset, self.patch_size).to(self.device)
            input_dict["prefix_dict"] = dict(latent=prefix, grid_id=grid[None].repeat(B, 1, 1))
            return input_dict

    return PrefixTrainer


def build_config(args, upstream):
    from configs import VA_CONFIGS

    config = VA_CONFIGS["robotwin_train"]
    config.wan22_pretrained_model_name_or_path = args.model
    config.dataset_path = args.data
    config.empty_emb_path = os.path.join(args.data, "empty_emb.pt")
    config.save_root = args.save_root
    config.enable_wandb = args.wandb
    config.load_worker = args.workers
    config.num_steps = args.num_steps
    config.save_interval = args.save_interval
    config.learning_rate = args.lr
    config.batch_size = 1
    config.gradient_accumulation_steps = args.grad_accum
    config.prefix_keys = args.prefix_keys
    config.prefix_drop_prob = args.prefix_drop_prob
    config.prefix_missing = args.prefix_missing
    config.cfg_prob = args.cfg_prob
    config.text_source = args.text_source
    config.text_fallback_prob = args.text_fallback_prob
    config.tasks = args.tasks
    if args.resume_from:
        config.resume_from = args.resume_from
    return config


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--lingbot-root",
        default=str(DEFAULT_LINGBOT_ROOT),
        help=f"upstream lingbot-va checkout at {UPSTREAM_COMMIT} (default: %(default)s)",
    )
    ap.add_argument("--model", required=True, help="checkpoint dir with transformer/")
    ap.add_argument("--data", required=True, help="convert.py output (index.jsonl)")
    ap.add_argument("--save-root", required=True)
    ap.add_argument(
        "--prefix-keys",
        nargs="*",
        default=["overlay"],
        help="prefix images in order: overlay | box trace point | start | goal",
    )
    ap.add_argument("--prefix-drop-prob", type=float, default=0.1)
    ap.add_argument(
        "--prefix-missing",
        choices=["drop", "skip"],
        default="drop",
        help="sample lacks a requested image: drop that image, or skip the sample",
    )
    ap.add_argument("--cfg-prob", type=float, default=0.1)
    ap.add_argument(
        "--text-source",
        choices=["lrich", "lcoord"],
        default="lrich",
        help="lcoord: the subtask's marks as text coordinates (run convert.py lcoord first)",
    )
    ap.add_argument(
        "--text-fallback-prob",
        type=float,
        default=0.1,
        help="with --text-source lcoord, chance of the natural L_rich text instead",
    )
    ap.add_argument("--num-steps", type=int, default=50000)
    ap.add_argument("--save-interval", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--resume-from")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    upstream, prefix_grid_id = import_upstream(args.lingbot_root)
    build_config(args, upstream)  # mutates VA_CONFIGS["robotwin_train"], read by upstream.run
    upstream.Trainer = build_trainer_class(upstream, prefix_grid_id)
    upstream.init_logger()
    upstream.run(types.SimpleNamespace(config_name="robotwin_train", save_root=args.save_root))


if __name__ == "__main__":
    main()
