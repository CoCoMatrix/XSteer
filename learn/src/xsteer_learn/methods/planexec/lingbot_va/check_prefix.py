"""Sanity check: the prefix images change the model's prediction (same noise, same sample).

    CUDA_VISIBLE_DEVICES=0 python -m xsteer_learn.methods.planexec.lingbot_va.check_prefix \
        --model <dir with transformer/> --data <convert.py output>
"""

from __future__ import annotations

import argparse
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    from .train import DEFAULT_LINGBOT_ROOT

    ap.add_argument("--lingbot-root", default=str(DEFAULT_LINGBOT_ROOT))
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--index", type=int, default=0)
    args = ap.parse_args()

    from .train import import_upstream

    upstream, prefix_grid_id = import_upstream(args.lingbot_root)
    from modules.utils import load_transformer
    from utils import FlowMatchScheduler, get_mesh_id

    from configs import VA_CONFIGS

    from .dataset import G1PrefixLatentDataset

    cfg = VA_CONFIGS["robotwin_train"]
    cfg.dataset_path = args.data
    cfg.empty_emb_path = os.path.join(args.data, "empty_emb.pt")
    cfg.prefix_keys, cfg.prefix_drop_prob, cfg.prefix_missing = ["overlay"], 0.0, "skip"
    cfg.cfg_prob = 0.0
    ds = G1PrefixLatentDataset(cfg)
    item = ds[args.index]
    dev = torch.device("cuda")
    model = load_transformer(
        os.path.join(args.model, "transformer"),
        torch_dtype=torch.bfloat16,
        torch_device=dev,
        attn_mode="flex",
    ).eval()
    sched_v = FlowMatchScheduler(shift=cfg.snr_shift, sigma_min=0.0, extra_one_step=True)
    sched_a = FlowMatchScheduler(shift=cfg.action_snr_shift, sigma_min=0.0, extra_one_step=True)
    sched_v.set_timesteps(1000, training=True)
    sched_a.set_timesteps(1000, training=True)
    torch.manual_seed(0)

    def group(x, sched, action):
        x = x[None].to(dev)
        F_ = x.shape[2]
        t = sched.timesteps[torch.full((F_,), 500)].to(dev)
        noise = torch.randn_like(x)
        p = (1, 1, 1) if action else (1, 2, 2)
        grid = get_mesh_id(
            x.shape[-3] // p[0],
            x.shape[-2] // p[1],
            x.shape[-1] // p[2],
            t=1 if action else 0,
            f_w=1,
            f_shift=0,
            action=action,
        ).to(dev)
        return dict(
            noisy_latents=sched.add_noise(x, noise, t, t_dim=2),
            latent=x,
            timesteps=t[None],
            cond_timesteps=torch.zeros_like(t)[None],
            grid_id=grid[None],
            text_emb=item["text_emb"][None].to(dev),
        )

    lat, act = group(item["latents"], sched_v, False), group(item["actions"], sched_a, True)
    outs = {}
    for name, prefix in [
        ("with_prefix", item["prefix_latents"]),
        ("no_prefix", item["prefix_latents"][:, :0]),
    ]:
        P, h, w = prefix.shape[1:]
        grid = prefix_grid_id(P, h, w, (item["latents"].shape[-2] - h) // 2).to(dev)
        inp = dict(
            latent_dict=dict(lat),
            action_dict=dict(act),
            chunk_size=2,
            window_size=64,
            prefix_dict=dict(latent=prefix[None].to(dev), grid_id=grid[None]),
        )
        with torch.no_grad():
            outs[name] = model(inp, train_mode=True)
    dv = (outs["with_prefix"][0] - outs["no_prefix"][0]).float().abs().mean().item()
    da = (outs["with_prefix"][1] - outs["no_prefix"][1]).float().abs().mean().item()
    n = item["prefix_latents"].shape[1]
    print(f"prefix images: {n}; mean |diff| video {dv:.4g}, action {da:.4g}")
    assert dv > 0 and da > 0, "prefix has no effect"


if __name__ == "__main__":
    main()
