"""Exact L2 clipping on the local pieces of a two-dimensional hybrid FSDP2 mesh."""
import os
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard


@torch.no_grad()
def clip_global_grad_norm_(parameters, max_norm):
    world = dist.get_world_size()
    rank = dist.get_rank()
    squares = []
    local_grads = []
    for param in parameters:
        grad = param.grad
        if grad is None:
            continue
        if not isinstance(grad, DTensor):
            raise ValueError("Expected FSDP2 DTensor gradients")
        mesh = grad.device_mesh
        if mesh.ndim != 2 or mesh.size() != world or mesh.mesh.shape[1]!=int(os.environ["LOCAL_WORLD_SIZE"]):
            raise ValueError("Unexpected per-pod shard mesh")
        coord = mesh.get_coordinate()
        placements = grad.placements
        if not all(isinstance(p, (Shard, Replicate)) for p in placements):
            raise ValueError(f"Unexpected gradient placements: {placements}")
        local = grad.to_local()
        local_grads.append(local)
        # Count every tensor element exactly once across the global 64-rank mesh.
        if all(not isinstance(p, Replicate) or i==0 for p,i in zip(placements, coord)):
            squares.append(torch.linalg.vector_norm(local, dtype=torch.float32).square())
    if not local_grads:
        raise ValueError("No gradients after synchronized backward")
    total = torch.stack(squares).sum() if squares else local_grads[0].new_zeros((), dtype=torch.float32)
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    norm = total.sqrt()
    scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    for grad in local_grads:
        grad.mul_(scale)
    return norm
