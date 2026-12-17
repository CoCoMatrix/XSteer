"""Check identical visibility and output/QKV gradients against the dense release predicate."""
import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

import torch
from ppu_attention import install


def run(source, device):
    tree = ast.parse(Path(source).read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ICLAttentionBackend']
    def mask(pred, b, h, nq, nk, **kw):
        return pred(0, 0, torch.arange(nq)[:, None], torch.arange(nk)[None, :])
    ns = {'torch':torch, '_compiled_create_block_mask':mask}
    exec(compile(tree, source, 'exec'), ns)
    backend = ns['ICLAttentionBackend']
    seq = torch.tensor([0]*8+[1]*4+[-1]*2)
    frame = torch.tensor([0,0,1,1,2,2,2,2,1,1,0,0,-1,-1])
    noise = torch.tensor([0,0,1,1,0,1,1,1,0,1,1,1,-1,-1])
    typ = torch.tensor([0,0,0,0,1,1,0,0,0,1,0,0,-1,-1])
    icl = torch.tensor([0]*6+[1]*2+[0]*2+[1]*2+[-1]*2)
    enc = torch.tensor([0,0,0,1,1])
    cases = [('build_training_self_mask',(seq,frame,noise,typ,icl,w,'cpu')) for w in (-1,0,1)]
    cases += [('build_training_self_mask',(seq,frame,noise,typ,torch.zeros_like(icl),2,'cpu')),('build_cross_mask',(seq,enc,'cpu'))]
    expected = [getattr(backend, name)(*args) for name,args in cases]
    module = SimpleNamespace(ICLAttentionBackend=backend)
    install(module)
    ns['_compiled_create_block_mask'] = module._compiled_create_block_mask
    torch.manual_seed(47)
    for (name,args), dense in zip(cases, expected):
        plan = getattr(backend,name)(*args)
        actual = torch.zeros_like(dense)
        for start,end,spans in plan:
            for a,b in spans: actual[start:end,a:b] = True
        assert torch.equal(actual,dense), name
        nq, nk = dense.shape
        source_tensors = [torch.randn(1,n,2,64,device=device).to(torch.bfloat16) for n in (nq,nk,nk)]
        weight = torch.randn_like(source_tensors[0])
        def calculate(reference):
            q,k,v=[x.clone().requires_grad_(True) for x in source_tensors]
            if reference:
                # Float32 math also covers the all-masked padding row.
                a,b,c = [x.transpose(1,2).float() for x in (q,k,v)]
                scores=(a@b.transpose(-1,-2))/8
                mask=dense.to(device)
                scores=scores.masked_fill(~mask,float('-inf'))
                scores=torch.where(mask.any(-1,keepdim=True),scores,torch.zeros_like(scores))
                probs=scores.softmax(-1)*mask
                out=(probs@c).transpose(1,2)
            else:
                out=backend.apply(q,k,v,block_mask=plan,cross_attention=name=='build_cross_mask').float()
            grads=torch.autograd.grad((out*weight).sum(), (q,k,v))
            return [out,*grads]
        for actual, reference in zip(calculate(False), calculate(True)):
            torch.testing.assert_close(actual.float(),reference.float(),atol=0.06,rtol=0.025)
    print('PPU_ATTENTION_REFERENCE_PASS',device,'mask and output/dQ/dK/dV',len(cases),'cases',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    run(a.source,a.device)
