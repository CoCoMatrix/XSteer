"""Resume the same 40-rank run at a committed epoch boundary."""
import hashlib
import json
import os
import random
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict


def load_state(trainer, checkpoint, rank, group, world, steps_per_epoch, device):
    marker = json.loads((checkpoint / "COMPLETE.json").read_bytes())
    step, epoch = marker["step"], marker["epoch"]
    if marker["world"] != world or step != epoch * steps_per_epoch:
        raise ValueError("Parent checkpoint shape or epoch differs from the current run")
    metadata = dcp.FileSystemReader(checkpoint).read_metadata()
    model, optimizer = get_state_dict(trainer.transformer, trainer.optimizer)
    source_model = {k[6:] for k in metadata.state_dict_metadata if k.startswith("model.")}
    if set(model) != source_model:
        raise ValueError("parent and destination model keys differ")
    saved = {}
    for path in metadata.planner_data.values():
        if list(path[:2]) == ["optimizer", "state"]:
            saved.setdefault(path[2], set()).add(path[3])
    if not saved or not set(saved).issubset(optimizer["state"]):
        raise ValueError("parent Adam history cannot be mapped to this model")
    for name, fields in saved.items():
        if fields != {"step", "exp_avg", "exp_avg_sq"} or fields != set(optimizer["state"][name]):
            raise ValueError(f"Adam state mismatch for {name}")
    unused = set(optimizer["state"]) - set(saved)
    for name in unused:
        del optimizer["state"][name]
    dcp.load({"model": model, "optimizer": optimizer}, checkpoint_id=checkpoint, process_group=group)
    for name in unused:
        optimizer["state"][name] = {}
    result = set_state_dict(trainer.transformer, trainer.optimizer,
                            model_state_dict=model, optim_state_dict=optimizer)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(result)
    for param in list(trainer.optimizer.state):
        if not trainer.optimizer.state[param]:
            del trainer.optimizer.state[param]
    state = torch.load(checkpoint / f"rank-{rank:02d}-rng.pt", map_location="cpu", weights_only=False)
    assert state["step"] == step and state["epoch"] == epoch
    trainer.lr_scheduler.load_state_dict(state["lr_scheduler"])
    assert trainer.lr_scheduler.last_epoch == step
    updates = {int(s["step"].item()) for s in trainer.optimizer.state.values()}
    assert 0 < min(updates) <= max(updates) == state["committed"] <= step
    assert len(trainer.optimizer.state) == len(saved)
    torch.set_rng_state(state["cpu"])
    if device is not None:
        torch.cuda.set_rng_state(state["ppu"], device)
    random.setstate(state["python"])
    trainer.step = step
    return epoch, state["committed"]


def restore(trainer, rank, group, world, steps_per_epoch):
    run, attempt = [Path(os.environ[key]) for key in ("RUN", "ATTEMPT")]
    gate = json.loads((attempt / "release.json").read_bytes())
    step, epoch = gate["step"], gate["epoch"]
    checkpoint = run / "checkpoints" / f"epoch-{epoch:02d}-step-{step:06d}"
    if (run / "metrics" / f"{step+1:06d}.json").exists():
        raise RuntimeError("Newer metrics exist than the chosen checkpoint")
    old_plan = json.loads((run / "plan.json").read_bytes())
    assert hashlib.sha256(Path(old_plan["source_manifest"]).read_bytes()).hexdigest() == old_plan["source_sha256"]
    local = Path(os.environ["LOCAL_CHECKPOINT"])
    assert json.loads((local/"COMPLETE.json").read_bytes()) == json.loads((checkpoint/"COMPLETE.json").read_bytes())
    fingerprints = [None] * world
    torch.distributed.all_gather_object(fingerprints, (local/"fingerprint").read_text(), group=group)
    if len(set(fingerprints)) != 1:
        raise ValueError("Nodes staged different checkpoint bytes")
    return load_state(trainer, local, rank, group, world, steps_per_epoch, int(os.environ["LOCAL_RANK"]))
