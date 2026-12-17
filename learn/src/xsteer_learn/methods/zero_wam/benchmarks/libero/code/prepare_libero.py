"""Encode whole causal episodes once with the pretrained frozen VAE; never join old 33-frame windows."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import torch
import numpy as np
import h5py
from wan_va.modules.utils import load_vae

w,run = (Path(os.environ[k]) for k in ('W','RUN'))
tasks=json.loads((w/'manifest/tasks.json').read_bytes())
pairs=json.loads((w/'manifest/pairs.json').read_bytes())


@torch.inference_mode()
def encode(vae, rgb):
    n=len(rgb)
    t=1+(n-1)//4
    x=torch.from_numpy(np.ascontiguousarray(rgb[:4*(t-1)+1,::-1])).permute(3,0,1,2)[None]
    x=x.to('cuda',torch.bfloat16)/127.5-1
    z=vae.encode(x).latent_dist.mode().float()
    mean=z.new_tensor(vae.config.latents_mean).view(1,-1,1,1,1)
    std=z.new_tensor(vae.config.latents_std).view_as(mean)
    out=((z-mean)/std)[0].to(torch.bfloat16).cpu()
    assert out.shape==(48,t,8,8) and torch.isfinite(out).all()
    return out


def worker(slot):
    node=int(os.environ['NODE_RANK'])
    torch.cuda.set_device(slot)
    torch.set_num_threads(1)
    task=tasks[node*8+slot]
    raw=Path(os.environ['ROBOT_DATA'])/task['file']
    local=w/f'source-{slot}.h5'
    shutil.copyfile(raw,local)
    assert local.stat().st_size==task['source_bytes']
    vae=load_vae(str(w/'model/vae'),torch.bfloat16,'cuda').eval().requires_grad_(False)
    target=run/'episode_latents'
    target.mkdir(exist_ok=True)
    count=0
    with h5py.File(local,'r') as src:
        for i,row in enumerate(pairs):
            if row['task']!=task['task']: continue
            e=src['data'][row['episode']]
            actions=torch.from_numpy(e['actions'][:].astype('float32'))
            assert actions.shape==(row['frames'],7) and torch.isfinite(actions).all()
            z=torch.cat([encode(vae,e['obs/'+cam][:]) for cam in ('agentview_rgb','eye_in_hand_rgb')],dim=-1)
            obj=dict(id=i,task=row['task'],episode=row['episode'],latents=z,actions=actions)
            temp=w/f'encoded-{slot}.pt'
            torch.save(obj,temp)
            dest=target/f'{i:04}.pt'
            shutil.copyfile(temp,dest)
            assert dest.stat().st_size==temp.stat().st_size
            count+=1
    assert count==50
    local.unlink()
    print('EPISODE_ENCODING_COMPLETE',task['task'],count,flush=True)


if __name__=='__main__':
    if len(sys.argv)>1:
        worker(int(sys.argv[1]))
    else:
        # Metadata layout for the released seven-channel action normalizer.
        meta=w/'actions/meta';meta.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(w/'manifest/action_stats.json',meta/'action_stats.json')
        transform={'states':[], 'actions':[]}
        for feature,column in [('arm.position','arm'),('effector.position','gripper')]:
            transform['states'].append({'observation.state.'+feature:{'origin_keys':column}})
            transform['actions'].append({'action.'+feature:{'origin_keys':column,'absolute_value':False}})
        (meta/'action_transform.yaml').write_text(json.dumps(transform))
        (w/'human').mkdir(exist_ok=True)
        for i in range(40):
            src=Path(os.environ['SOURCE_RUN'])/'latents'/f'h{i}.pt'
            shutil.copyfile(src,w/'human'/src.name)
            z=torch.load(w/'human'/src.name,weights_only=True)
            assert z.shape==(48,9,8,8) and torch.isfinite(z).all()
        cached=run/'episode_latents'
        for row_id in range(len(pairs)):
            if (cached/f'{row_id:04d}.pt').stat().st_size<=0:raise ValueError(row_id)
