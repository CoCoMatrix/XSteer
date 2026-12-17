"""Stream the complete local parameter shard to a disposable node-local comparison file."""
import hashlib
import json
import math
from pathlib import Path
import torch
CHUNK=1<<20
PROTOCOL='exact-mask-numeric-update-v3'
LOSS_RTOL=1e-3
LOSS_ATOL=1e-7
UPDATE_RTOL=0.035
KEYS=('latent_loss','action_loss','mcp_loss','total_norm')

def local(p):
    x=p.detach()
    return x.to_local() if hasattr(x,'to_local') else x

def capture_parent(model):
    return [local(p).to('cpu',copy=True).contiguous().reshape(-1) for p in model.parameters()]

def layout(model):
    meta=[(name,str(local(p).dtype),tuple(local(p).shape)) for name,p in model.named_parameters()]
    return hashlib.sha256(json.dumps(meta).encode()).hexdigest()

def squared(d):
    return torch.linalg.vector_norm(d,dtype=torch.float64).item()**2

def stream_update(model, before, path, mode):
    """Identical starting weights imply deltaA - deltaB == postA - postB."""
    assert mode in ('unsplit','reference','optimized')
    norm=error=0.
    numel=0
    with Path(path).open({'unsplit':'wb','reference':'r+b','optimized':'rb'}[mode]) as fp:
        for idx,p in enumerate(model.parameters()):
            v=local(p).contiguous().reshape(-1)
            for begin in range(0,v.numel(),CHUNK):
                cpu=v[begin:begin+CHUNK].cpu().contiguous()
                size=cpu.numel()*cpu.element_size()
                if before is not None:
                    base=before[idx][begin:begin+cpu.numel()]
                    norm+=squared(cpu.float()-base.float())
                if mode!='unsplit':
                    buf=bytearray(fp.read(size))
                    if len(buf)!=size:raise ValueError('truncated prior parameter shard')
                    prev=torch.frombuffer(buf,dtype=cpu.dtype)
                    error+=squared(cpu.float()-prev.float())
                    if mode=='reference':fp.seek(-size,1)
                if mode!='optimized':fp.write(cpu.view(torch.uint8).numpy().tobytes())
                numel+=cpu.numel()
        if mode!='unsplit' and fp.read(1):raise ValueError('unconsumed prior parameter bytes')
    return dict(norm_sq=norm,error_sq=error,numel=numel)

def numeric(rows):
    components={}
    for idx,name in enumerate(KEYS):
        ref=[r['prior_losses'][idx] for r in rows];obs=[r['losses'][idx] for r in rows]
        a,b=math.fsum(ref)/len(ref),math.fsum(obs)/len(obs)
        absolute=abs(a-b)
        # total_norm is a gradient diagnostic, separate from the three actual loss terms.
        rt,at=(.02,.0001) if name=='total_norm' else (LOSS_RTOL,LOSS_ATOL)
        components[name]=dict(reference=a,observed=b,abs_error=absolute,relative_error=absolute/max(abs(a),at),
            max_rank_relative_error=max(abs(x-y)/max(abs(x),at) for x,y in zip(ref,obs)),
            passed=absolute <= at+rt*abs(a) and all(abs(x-y)<=.0001+.02*abs(x) for x,y in zip(ref,obs)))
    ref_sq=math.fsum(r['prior_norm_sq'] for r in rows)
    err_sq=math.fsum(r['error_sq'] for r in rows)
    ratio=math.sqrt(err_sq/ref_sq) if ref_sq>0 else None
    return dict(components=components,update_relative_l2=ratio,physical_elements=sum(r['numel'] for r in rows),
                passed=all(c['passed'] for c in components.values()) and ratio is not None and ratio<=UPDATE_RTOL)
