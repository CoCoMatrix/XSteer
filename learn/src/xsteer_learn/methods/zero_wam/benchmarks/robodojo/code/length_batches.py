"""Use length-local global batches; keep the original per-epoch permutation and its exact tail."""
import random
import torch
from torch.utils.data import default_collate


def global_batches(lengths, epoch, batch_size, pool_batches=64):
    order = torch.randperm(len(lengths), generator=torch.Generator().manual_seed(42 + epoch)).tolist()
    whole = len(order) // batch_size * batch_size
    rng = random.Random(22004 + epoch)
    pool_width = pool_batches * batch_size
    for offset in range(0, whole, pool_width):
        # Stable sort leaves equal-length samples in their original shuffled order.
        pool = sorted(order[offset:min(whole, offset + pool_width)], key=lengths.__getitem__)
        blocks = [pool[a:a+batch_size] for a in range(0,len(pool),batch_size)]
        rng.shuffle(blocks)
        for block in blocks:
            rng.shuffle(block)
            yield block
    if whole < len(order):
        yield order[whole:]


def epoch_batches(dataset,epoch,rank,world,batch_size):
    if batch_size != world:
        raise ValueError('This run uses exactly one window per rank.')
    lengths = [b-a for _,a,b in dataset.windows]
    for group in global_batches(lengths,epoch,batch_size):
        n=len(group)
        active=rank<n
        sample=group[rank % n]
        batch=default_collate([dataset[sample]])
        yield n,1,[(0,batch,world/n if active else 0.)]
