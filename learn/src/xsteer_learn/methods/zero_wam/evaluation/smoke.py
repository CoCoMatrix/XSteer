"""CPU test with the real ICL transformer, a tiny random configuration and synthetic latents."""
from types import SimpleNamespace
import json
import sys
import numpy as np
import torch

from .worker import ROOT, SLUGS, adapter

sys.path.insert(0, str(ROOT / "core/repo"))
from .sampler import Sampler, configure, install, icl_model, FlowMatchScheduler


def fixture(spec):
    if spec.PLATFORM == "robotwin":
        return json.loads((ROOT / "core/repo/wan_va/assets/norm_stats/robotwin_icl.json").read_bytes())
    if spec.PLATFORM == "robocasa_gr1":
        return dict(raw_indices=spec.contract.RAW, model_slots=spec.SLOTS,
                    q01=[-1.] * 29, q99=[1.] * 29)
    widths = {"robodojo": (0, 12, 2), "libero": (0, 6, 1), "robocasa365": (5, 6, 1)}
    return {"norm_stats": {"action." + key + ".position": dict(q01=[-1.] * n, q99=[1.] * n)
                           for key, n in zip(("hand", "arm", "effector"), widths[spec.PLATFORM])}}


class Synthetic(Sampler):
    def __init__(self, spec):
        self.spec = spec
        self.job_config = cfg = configure(spec, fixture(spec))
        cfg.num_inference_steps = cfg.action_num_inference_steps = 2
        self.env_type, self.cache_name = cfg.env_type, "pos"
        self.device, self.dtype = torch.device("cpu"), torch.float32
        self.streaming_vae = SimpleNamespace(clear_cache=lambda: None)
        self.streaming_vae_half = None
        self.vae = SimpleNamespace(config=SimpleNamespace(latents_mean=[0.] * 48))
        self.empty_text_emb = torch.zeros((1, 4, 32))
        self.transformer = icl_model.WanICLTransformer3DModel(
            num_attention_heads=1, attention_head_dim=32, text_dim=32, freq_dim=32,
            ffn_dim=64, num_layers=1, action_inner_dim=32, action_ffn_dim=64,
            attn_window=spec.WINDOW, enable_mcp=False).eval()
        self.scheduler = FlowMatchScheduler(shift=cfg.snr_shift, sigma_min=0., extra_one_step=True)
        self.action_scheduler = FlowMatchScheduler(shift=cfg.action_snr_shift, sigma_min=0., extra_one_step=True)

    def text(self, instruction):
        return torch.ones_like(self.empty_text_emb)

    def demo(self, path, expected):
        return torch.ones((1, 48, 1, 4, 4))

    def _encode_initial_obs(self, obs):
        return torch.zeros((1, 48, 1, self.latent_height, self.latent_width))

    def _encode_obs(self, obs):
        assert len(obs["obs"]) == 4 * (1 if self.chunk_idx == 0 else self.spec.CHUNK)
        return self._encode_initial_obs(obs).repeat(1, 1, len(obs["obs"]) // 4, 1, 1)


def main():
    torch.set_num_threads(2)
    install(icl_model)
    for name in SLUGS:
        spec = adapter(name)
        policy = Synthetic(spec)
        image = dict.fromkeys(spec.CAMERAS.values())
        start = [7, "Place the block in the tray.", "sample", "synthetic"]
        first, receipt = policy.predict([image], start)
        second, _ = policy.predict([image] * len(first))
        assert len(first) == spec.ACTIONS_PER_FRAME
        assert len(second) == spec.CHUNK * spec.ACTIONS_PER_FRAME
        assert receipt["attn_window"] == spec.WINDOW and np.isfinite(second).all()
        print(name, first.shape, second.shape, "OK", flush=True)


if __name__ == "__main__":
    main()
