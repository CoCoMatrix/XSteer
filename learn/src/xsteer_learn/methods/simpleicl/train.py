"""SimpleICL training entry for xsteer fine-tunes: same as simpleicl.training, but when SICL_INIT names a
released SimpleICL checkpoint (e.g. shared_ctx/model.pt), the freshly built model is initialised from it:
video-expert LoRA + trainable submodules load as released; action-expert tensors load where shapes match
(action_encoder / head are new because the action dim differs); proprio_encoder loads only if its shape matches.
"""

import logging
import os

import hydra
import simpleicl.runtime as rt
import torch
import torch.distributed as dist
from omegaconf import DictConfig
from simpleicl.models.wan22.helpers.lora import load_state_dict_lora_aware
from simpleicl.utils.config_resolvers import register_default_resolvers

register_default_resolvers()
log = logging.getLogger("xsteer_init")
_instantiate = rt.instantiate


def _load_matching(module, state, name):
    own = module.state_dict()
    ok = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    skipped = sorted(k for k in state if k not in ok)
    module.load_state_dict(ok, strict=False)
    missing = sorted(k for k in own if k not in ok)
    print(
        f"[init] {name}: loaded {len(ok)} tensors, skipped {skipped}, left as built {missing}",
        flush=True,
    )


def init_from_icl(model, path):
    payload = torch.load(path, map_location="cpu")
    if "lora" not in payload:
        raise ValueError(
            f"{path}: expected a LoRA (shared_ctx/text_only) checkpoint, keys={list(payload)}"
        )
    load_state_dict_lora_aware(model.video_expert, payload["lora"])
    print(
        f"[init] video_expert: loaded {len(payload['lora'])} LoRA/trainable tensors from {path}",
        flush=True,
    )
    _load_matching(model.action_expert, payload["action_expert"], "action_expert")
    if model.proprio_encoder is not None and "proprio_encoder" in payload:
        _load_matching(model.proprio_encoder, payload["proprio_encoder"], "proprio_encoder")


def instantiate(cfg, *args, **kwargs):
    obj = _instantiate(cfg, *args, **kwargs)
    path = os.environ.get("SICL_INIT")
    if path and hasattr(obj, "action_expert") and hasattr(obj, "video_expert"):
        init_from_icl(obj, path)
    return obj


rt.instantiate = instantiate


@hydra.main(config_path="pkg://simpleicl.configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    try:
        rt.run_training(cfg)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
