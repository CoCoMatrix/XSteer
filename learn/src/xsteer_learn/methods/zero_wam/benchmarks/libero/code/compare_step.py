"""Run a disposable real FSDP update. Each rank compares its complete local state."""
import hashlib
import json
import math
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist
from length_batches import epoch_batches


def tensor_hash(tensor):
    value = tensor.detach()
    if hasattr(value, "to_local"):
        value = value.to_local()
    digest = hashlib.sha256()
    digest.update(str((str(value.dtype), tuple(value.shape))).encode())
    raw = value.contiguous().reshape(-1).view(torch.uint8)
    for block in raw.split(8 << 20):
        digest.update(block.cpu().numpy().tobytes())
    return digest.hexdigest()


def encode(obj):
    if isinstance(obj, torch.Tensor):
        return tensor_hash(obj)
    if isinstance(obj, dict):
        return {key: encode(val) for key, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [encode(v) for v in obj]
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    raise TypeError(type(obj).__name__)


def digest(obj):
    raw = json.dumps(encode(obj), sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def parameters(trainer):
    return digest(dict(trainer.transformer.named_parameters()))


def probe(trainer, dataset, epoch, rank, world, group, mode, masks):
    if mode not in ("reference", "optimized"):
        raise ValueError(mode)
    attempt = Path(os.environ["ATTEMPT"])
    directory = Path(os.environ["W"]) / "step-comparison"
    directory.mkdir(exist_ok=True)
    reference = directory / f"ref-{rank:02}.json"
    row = {"step": trainer.step + 1, "rank": rank, "parent_parameters": parameters(trainer)}
    valid, passes, stream = next(epoch_batches(dataset, epoch, rank, world, batch_size=world))
    micro, batch, weight = list(stream)[0]
    assert valid == world and passes == 1 and weight == 1 and micro == 0
    trainer.gradient_accumulation_steps = passes
    row["input"] = digest(batch)
    original = trainer._prepare_input_dict

    def prepare(*args, **kwargs):
        inputs = original(*args, **kwargs)
        row["model_input"] = digest(inputs)
        return inputs

    trainer._prepare_input_dict = prepare
    result = trainer._train_step(batch, micro)
    if result["optimizer_step_skipped"]:
        raise ValueError("The comparison step did not update parameters")
    if not all(math.isfinite(float(result[k].item()))
               for k in ("latent_loss", "action_loss", "mcp_loss", "total_norm")):
        raise ValueError("Nonfinite result")
    row["losses_and_norm"] = digest(result)
    row["parameters"] = parameters(trainer)
    if row["parent_parameters"] == row["parameters"]:
        raise ValueError("Parameter shard did not change")
    names = {p: name for name, p in trainer.transformer.named_parameters()}
    row["adam"] = digest({names[p]: s for p, s in trainer.optimizer.state.items()})
    row["scheduler"] = digest(trainer.lr_scheduler.state_dict())
    row["rng"] = digest((random.getstate(), torch.get_rng_state(), torch.cuda.get_rng_state()))
    if mode == "reference":
        reference.write_text(json.dumps(row))
        dist.barrier(group=group)
        return
    ref = json.loads(reference.read_bytes())
    differ = [k for k in row if row[k] != ref[k]]
    if not all(v["hits"] and v["misses"] for v in masks.values()):
        differ.append("cache_hit_path")
    audit = {"rank": rank, "diff": differ, "digests": row, "mask_cache": masks}
    audits = [None] * world
    dist.all_gather_object(audits, audit, group=group)
    success = all(not a["diff"] for a in audits) and len({a["rank"] for a in audits}) == world
    if rank == 0:
        (attempt/"receipts"/"libero-cache-same-step.json").write_text(json.dumps(
            {"passed": success, "world": world, "checkpoint_step": trainer.step,
             "probe_step": trainer.step + 1, "ranks": audits}, allow_nan=False))
    dist.barrier(group=group)
    if not success:
        raise RuntimeError("Real update differs. See libero-cache-same-step.json.")
