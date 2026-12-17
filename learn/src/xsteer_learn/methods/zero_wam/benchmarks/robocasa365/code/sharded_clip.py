"""Exact L2 clipping on the local pieces of a one-dimensional FSDP2 mesh."""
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
        if mesh.ndim != 1 or mesh.size() != world:
            raise ValueError("Gradient clipping needs the complete one-dimensional world mesh")
        placement, = grad.placements
        if not isinstance(placement, (Shard, Replicate)):
            raise ValueError(f"Unexpected placement {placement}")
        local = grad.to_local()
        local_grads.append(local)
        if isinstance(placement, Shard) or rank == 0:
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
