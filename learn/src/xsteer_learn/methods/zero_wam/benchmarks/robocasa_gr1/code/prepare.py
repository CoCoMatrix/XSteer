"""Prepare full-episode frozen latents and shared GR1 task prefixes on internal OSS."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import gc, hashlib, json, os, subprocess, sys, time

import numpy as np
import torch
from io_checked import copy_checked, digest
from action_contract import extract, RAW, SLOTS

work,run,model=[Path(os.environ[k]) for k in ('W','RUN','MODEL')]
plan=json.loads((run/'plan.json').read_bytes())
root=Path(plan['robot_root'])
node=int(os.environ['NODE_RANK'])
pods=int(os.environ['PODS'])
shards=run/'episode_latents'
local=work/'episode_latents'

def write_json(path,obj):
    path.write_text(json.dumps(obj,allow_nan=False))

def wait_json(path):
    stop=time.monotonic()+86400
    while time.monotonic()<stop:
        try: return json.loads(path.read_bytes())
        except (ValueError,OSError):time.sleep(4)
    raise TimeoutError(path)

def episodes():
    rows=[]
    for task in sorted(plan['tasks']):
        d=root/('gr1_unified.'+task)
        for ep in map(json.loads,(d/'meta/episodes.jsonl').read_text().splitlines()):
            i=ep['episode_index']
            assert 0<=i<1000
            rows.append(dict(ep=len(rows),task=task,idx=i,n=ep['length']))
    assert len(rows)==len({(r['task'],r['idx']) for r in rows})==plan['episodes']
    assert sum(r['n'] for r in rows)==plan['frames']
    assert len(rows)==24000 and set(r['task'] for r in rows)==set(plan['tasks'])
    write_json(work/'episodes.json',rows)

def rgb(src):
    args=[os.environ['FFMPEG'],'-nostdin','-v','error','-xerror','-threads','1','-i',str(src),'-an','-filter_threads','1','-vf','scale=128:128:flags=area','-threads','1','-vsync','0','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    frames=np.frombuffer(subprocess.check_output(args,timeout=600),np.uint8).reshape(-1,128,128,3)
    if len(frames)<2: raise ValueError(src)
    return frames

def latents(vae,frames,dev):
    # Wan's causal encoder carries its internal cache across its own four-frame blocks.
    pixels=torch.from_numpy(frames.copy()).permute(3,0,1,2).unsqueeze(0).to(dev,torch.bfloat16)/127.5-1
    z=vae.encode(pixels).latent_dist.mode().float()
    mu=z.new_tensor(vae.config.latents_mean).view(1,-1,1,1,1)
    sd=z.new_tensor(vae.config.latents_std).view_as(mu)
    z=((z-mu)/sd)[0].to(torch.bfloat16).cpu().contiguous()
    assert z.shape==(48,1+(len(frames)-1)//4,8,8) and torch.isfinite(z).all()
    return z

def prefixes():
    from wan_va.modules.utils import load_text_encoder,load_tokenizer,load_vae
    from wan_va.wan_va_server import VA_Server
    ctx=SimpleNamespace(device=torch.device('cuda:0'),dtype=torch.bfloat16)
    names=sorted(plan['tasks'])[node::pods]
    shared=run/'prefixes'
    for k in ('text','human_latent'):
        (shared/k).mkdir(parents=True,exist_ok=True)
        (work/k).mkdir(exist_ok=True)
    ctx.tokenizer=load_tokenizer(str(model/'tokenizer'))
    ctx.text_encoder=load_text_encoder(str(model/'text_encoder'),ctx.dtype,ctx.device).eval()
    records={}
    with torch.inference_mode():
        for name in names:
            t=VA_Server._get_t5_prompt_embeds(ctx,plan['instructions'][name])[0].cpu().contiguous()
            assert t.shape==(512,4096) and torch.isfinite(t).all()
            p=work/'text'/(name+'.pt');torch.save(t,p)
            records[name]={'text':copy_checked(p,shared/'text'/p.name,read_back=True)}
    del ctx
    gc.collect();torch.cuda.empty_cache()
    vae=load_vae(str(work/'model/vae'),torch.bfloat16,'cuda:0').eval().requires_grad_(False)
    with torch.inference_mode():
        for name in names:
            ref=plan['tasks'][name]; source=Path(ref['path'])
            assert source.parent==Path(plan['human_root']) and source.name==name+'.mp4'
            assert digest(source)==ref['sha256']
            frames=rgb(source)
            selected=np.linspace(0,len(frames)-1,33).round().astype(int)
            h=latents(vae,frames[selected],'cuda:0')
            p=work/'human_latent'/(name+'.pt');torch.save(h,p)
            records[name].update(human_latent=copy_checked(p,shared/'human_latent'/p.name,read_back=True),indices=selected.tolist(),prompt_sha256=hashlib.sha256(plan['instructions'][name].encode()).hexdigest(),human_sha256=ref['sha256'])
    write_json(shared/f'part-{node:02d}.json',records)
    all_records={}
    for i in range(pods): all_records.update(wait_json(shared/f'part-{i:02d}.json'))
    assert all_records.keys()==plan['tasks'].keys()
    for name,rec in all_records.items():
        for k in ('text','human_latent'):
            p=work/k/(name+'.pt')
            if not p.exists():copy_checked(shared/k/p.name,p,expected=rec[k])
            assert digest(p)==rec[k]

@torch.inference_mode()
def encode(lane):
    import pyarrow.parquet as pq
    from wan_va.modules.utils import load_vae
    torch.set_num_threads(1); torch.cuda.set_device(lane)
    assert pods==5 and 0<=lane<16 and 0<=node<5
    r=node*16+lane
    vae=load_vae(str(work/'model/vae'),torch.bfloat16,'cuda').eval().requires_grad_(False)
    rows=json.loads((work/'episodes.json').read_bytes())[r::80]
    hashes={}
    for num,row in enumerate(rows,1):
        i=row['idx']; d=root/('gr1_unified.'+row['task']); stem=f'episode_{i:06d}'
        tbl=pq.read_table(d/'data/chunk-000'/(stem+'.parquet'),columns=['episode_index','timestamp','action'])
        times=np.asarray(tbl['timestamp'].to_pylist()).reshape(-1)
        assert np.allclose(np.diff(times),.05,atol=.0001) and np.all(np.asarray(tbl['episode_index'].to_pylist())==i)
        actions=extract(tbl['action'].to_pylist())
        f=work/f'{lane}.mp4'
        copy_checked(d/'videos/chunk-000/observation.images.ego_view'/(stem+'.mp4'),f)
        frames=rgb(f); n=row['n']
        assert len(actions)==len(frames)==n
        z=latents(vae,frames[:4*((n-1)//4)+1],'cuda')
        p=local/(str(row['ep'])+'.pt')
        torch.save(dict(idx=i,n=n,task=row['task'],latents=z,raw_actions=torch.from_numpy(actions.copy())),p)
        hashes[p.name]=copy_checked(p,shards/p.name)
        if num==1 or num%20==0:write_json(run/'progress'/f'encode-{r:02d}.json',dict(encoded=num,total=len(rows)))
    write_json(shards/f'rank-{r:02d}.json',hashes)

def stage():
    records={}
    for i in range(80):
        rec=wait_json(shards/f'rank-{i:02d}.json')
        if rec.keys() & records.keys():raise ValueError('Duplicate episode in encoding manifest')
        records.update(rec)
    assert len(records)==plan['episodes']
    def pull(item):
        name,h=item
        if not (local/name).exists():copy_checked(shards/name,local/name,expected=h)
        else: assert digest(local/name)==h
    with ThreadPoolExecutor(6) as pool:list(pool.map(pull,records.items()))
    if node==0:
        matrix=np.lib.format.open_memmap(work/'norm-input.npy','w+',np.float32,(plan['frames'],29))
        start=0
        for name in records:
            raw=torch.load(local/name,mmap=True,map_location='cpu',weights_only=True)['raw_actions'].numpy()
            matrix[start:start+len(raw)]=raw; start+=len(raw)
        assert start==plan['frames']
        bounds=np.array([np.quantile(matrix[:,i],[.01,.99]) for i in range(29)])
        assert np.isfinite(bounds).all()
        write_json(run/'action_stats.json',dict(method='absolute GR1 joint positions',raw_indices=RAW,model_slots=SLOTS,q01=bounds[:,0].tolist(),q99=bounds[:,1].tolist(),rows=start))
        del matrix
        (work/'norm-input.npy').unlink()
    norm=wait_json(run/'action_stats.json')
    assert norm['rows']==plan['frames']
    write_json(work/'action_stats.json',norm)
    write_json(run/'progress'/f'latents-node-{node}.json',dict(episodes=len(records),ready=True))

if __name__=='__main__':
    if sys.argv[1]=='encode': encode(int(sys.argv[2]))
    else: {'prefixes':prefixes,'stage':stage,'episodes':episodes}[sys.argv[1]]()
