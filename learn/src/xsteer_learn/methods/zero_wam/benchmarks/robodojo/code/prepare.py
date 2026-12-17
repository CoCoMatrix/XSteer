"""One complete causal encode per camera per episode. Keep bytes on node-local storage."""
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from io_checked import copy_checked,digest

w,run,old=[Path(os.environ[k]) for k in ('W','RUN','PREVIOUS')]
node=int(os.environ['NODE_RANK'])
def read(p): return json.loads(p.read_bytes())
rows=read(w/'manifest/episodes.json')
ready=read(w/'manifest/READY.json')
plan=read(run/'plan.json')
cache=run/'episode_latents'
local=w/'episode_latents'
def note(name,obj):
    (run/'progress'/name).write_text(json.dumps(obj))

def prefixes():
    tasks=read(w/'manifest/instructions.json')['tasks']
    parts={}
    for f in (old/'prefixes').glob('part-*.json'): parts.update(read(f))
    assert set(parts)==set(tasks)==set(plan['human_sha256'])
    assert digest(w/'manifest/episodes.json')==plan['manifest_sha256']
    assert all(plan['human_sha256'][r['task']]==r['human_sha256'] for r in read(w/'manifest/catalog.json'))
    for name in ('actions','text','human_latent'): (w/name).mkdir(exist_ok=True)
    def cp(task):
        rec=parts[task]
        assert hashlib.sha256(tasks[task].encode()).hexdigest()==rec['prompt_sha256']
        for d in ('text','human_latent'):
            n=task+'.pt';copy_checked(old/'prefixes'/d/n,w/d/n,rec[d])
        n=task+'.npy';copy_checked(old/'inputs/actions'/n,w/'actions'/n)
    with ThreadPoolExecutor(4) as ex: list(ex.map(cp,tasks))

def encode():
    import torch
    from wan_va.modules.utils import load_vae
    lane=int(sys.argv[2]);rank=node*8+lane
    torch.set_num_threads(1);torch.cuda.set_device(lane)
    vae=load_vae(str(w/'model/vae'),torch.bfloat16,'cuda').eval().requires_grad_(False)
    dstmeta=cache/f'rank-{rank:02d}.json'
    records={}
    with torch.inference_mode():
        for num,row in enumerate(rows[rank::80],1):
            eid=row['ep'];n=row['n'];t=1+(n-1)//4;lat=[]
            for v,rel in enumerate(row['views']):
                tmp=w/f'input-{lane}.mp4'
                copy_checked(Path(ready['robot_root'])/rel,tmp)
                cmd=[os.environ['FFMPEG'],'-nostdin','-v','error','-threads','1','-i',str(tmp),'-an','-filter_threads','1','-vf','scale=128:128:flags=area','-threads','1','-vsync','0','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
                b=subprocess.run(cmd,capture_output=True,timeout=300,check=True).stdout
                rgb=np.frombuffer(b,np.uint8).reshape(-1,128,128,3)
                assert len(rgb)==n
                x=torch.from_numpy(rgb[:4*(t-1)+1].copy()).permute(3,0,1,2).unsqueeze(0).to('cuda',torch.bfloat16)/127.5-1
                z=vae.encode(x).latent_dist.mode().float()
                mean=z.new_tensor(vae.config.latents_mean).view(1,-1,1,1,1)
                std=z.new_tensor(vae.config.latents_std).view_as(mean)
                out=((z-mean)/std)[0].to(torch.bfloat16).cpu()
                assert out.shape==(48,t,8,8) and torch.isfinite(out).all()
                lat.append(out)
            f=local/f'{eid}.pt'
            torch.save(dict(ep=eid,n=n,task=row['task'],latents=torch.cat(lat,dim=-1).contiguous()),f)
            records[str(eid)]=copy_checked(f,cache/f.name)
            if num==1 or num%10==0: note(f'encode-{rank:02d}.json',dict(encoded=num,planned=len(rows[rank::80])))
    dstmeta.write_text(json.dumps(records))
    note(f'encode-{rank:02d}.json',dict(encoded=len(records),complete=True))

def stage():
    allrows={}
    for rank in range(80):
        limit=time.monotonic()+14400
        while True:
            try: part=read(cache/f'rank-{rank:02d}.json');break
            except (OSError,ValueError):
                if time.monotonic()>limit: raise TimeoutError(rank)
                time.sleep(3)
        assert not (part.keys() & allrows.keys())
        allrows.update(part)
    assert set(allrows)=={str(row['ep']) for row in rows}
    def copy(k):
        f=k+'.pt'
        if (local/f).is_file(): assert digest(local/f)==allrows[k]
        else: copy_checked(cache/f,local/f,allrows[k])
    with ThreadPoolExecutor(6) as ex: list(ex.map(copy,allrows))
    note(f'latents-node-{node}.json',dict(episodes=len(allrows),complete=True))
if __name__=='__main__':
    {'prefixes':prefixes,'encode':encode,'stage':stage}[sys.argv[1]]()
