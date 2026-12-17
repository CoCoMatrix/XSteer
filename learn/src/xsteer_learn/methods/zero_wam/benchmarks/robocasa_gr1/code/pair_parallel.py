"""Two adjacent local PPUs cooperate on one window inside the existing FSDP mesh."""
import torch
import torch.distributed as dist
from torch.utils.data import default_collate
from length_batches import global_batches


class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local, group):
        ctx.group = group
        ctx.lane = dist.get_rank(group)
        parts = [torch.empty_like(local) for _ in range(2)]
        dist.all_gather(parts, local.contiguous(), group=group)
        return torch.cat(parts, 0)

    @staticmethod
    def backward(ctx, grad):
        # Every peer owns its downstream loss. The outer FSDP mean divides by
        # both peers, so the transpose of concatenation must SUM their gradients.
        full = grad.contiguous().clone()
        dist.all_reduce(full, group=ctx.group)
        return full.chunk(2, dim=0)[ctx.lane].contiguous(), None


def join(local, axis, group):
    return Gather.apply(local.movedim(axis, 0).contiguous(), group).movedim(0, axis).contiguous()


def split_ffn(fn, x, lane, group):
    # FeedForward is pointwise in the sequence axis. Padding is removed before
    # the residual or any loss; no real token loses access to history.
    n = x.shape[1]
    if n == 0:
        return fn(x)
    half = (n + 1) // 2
    if n % 2:
        x = torch.cat((x, torch.zeros_like(x[:, :1])), dim=1)
    return join(fn(x[:, lane*half:(lane+1)*half].contiguous()), 1, group)[:, :n]


def install_pair(module, group, *, split_tokens=True):
    lane = dist.get_rank(group)
    backend = module.ICLAttentionBackend
    attention = backend.apply
    def paired(q, k, v, *, block_mask, cross_attention):
        if q.shape[2] % 2 or not (q.shape[2] == k.shape[2] == v.shape[2]):
            raise ValueError("Cannot split this model's head layout evenly")
        heads = [t.chunk(2, dim=2)[lane].contiguous() for t in (q, k, v)]
        piece = attention(*heads, block_mask=block_mask, cross_attention=cross_attention)
        return join(piece, 2, group)
    backend.apply = staticmethod(paired)
    if not split_tokens:
        return
    original = module.FeedForward.forward
    def feedforward(model, x, *args, **kwargs):
        if any(isinstance(m, torch.nn.Dropout) and m.p != 0 for m in model.modules()):
            raise ValueError("Token partition requires the source's zero FFN dropout")
        return split_ffn(lambda t: original(model, t, *args, **kwargs), x, lane, group)
    module.FeedForward.forward = feedforward


def paired_batches(dataset, epoch, rank, world, batch_size=40, skip_batches=0):
    from topology import placement
    assert batch_size == 40
    logical, replicas, lane = placement(rank, world)
    lengths = [end-start for _,start,end in dataset.windows]
    for step, block in enumerate(global_batches(lengths, epoch, batch_size)):
        if step < skip_batches:
            continue
        valid = len(block)
        idx = block[logical % valid]
        weight = world/(replicas*valid) if logical < valid else 0.
        if hasattr(dataset, "consumed_indices") and logical < valid and lane == 0:
            dataset.consumed_indices.append(idx)
        yield valid, 1, [(0, default_collate([dataset[idx]]), weight)]
