"""Check the forward, gradients and weighted short batch against serial PyTorch."""
import os
import sys
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import distributed as d
from pair_parallel import install_pair


def attention(q,k,v,*,block_mask,cross_attention):
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)).transpose(1,2)


class Backend:
    apply=staticmethod(attention)


class FF(torch.nn.Sequential):
    pass


def main():
    device=sys.argv[1]
    if device=="cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    d.init_process_group("nccl" if device=="cuda" else "gloo")
    rank, world=d.get_rank(),d.get_world_size()
    from topology import placement
    logical,replicas,lane=placement(rank,world)
    pair=d.new_group([rank//2*2,rank//2*2+1],use_local_synchronization=True) if replicas==2 else None
    torch.manual_seed(24)
    m=FF(torch.nn.Linear(8,15),torch.nn.GELU(),torch.nn.Linear(15,8)).to(device)
    p=torch.nn.Linear(8,8).to(device)
    params=list(m.parameters())+list(p.parameters())
    g=torch.Generator().manual_seed(990+logical)
    x=torch.randn(1,11,8,generator=g).to(device)
    ref=[]
    for phase in ("plain","split"):
        if phase=="split" and replicas==2:
            install_pair(SimpleNamespace(ICLAttentionBackend=Backend,FeedForward=FF),pair)
        for active in (40,21):
            h=p(x)
            for _ in range(2):
                q=h.reshape(1,11,4,2)
                h=h+Backend.apply(q,q,q,block_mask=None,cross_attention=False).reshape_as(h)
                h=h+m(h)
            loss=h.square().mean()*(world/replicas/active if logical<active else 0)
            grads=torch.autograd.grad(loss,params)
            average=torch.cat([v.flatten() for v in grads]); d.all_reduce(average); average/=world
            if phase=="plain": ref.append((h.detach(),average))
            else:
                expected,gradient=ref.pop(0)
                torch.testing.assert_close(h,expected,atol=2e-5,rtol=4e-5)
                torch.testing.assert_close(average,gradient,atol=2e-5,rtol=5e-5)
    d.barrier()
    if rank==0:
        result=dict(device=device,world=world,full_and_partial_batch=True,forward_and_gradient=True)
        Path(sys.argv[2]).write_text(json.dumps(result));print(result,flush=True)
    d.destroy_process_group()


if __name__=="__main__":
    main()
