"""RoboDojo target video and absolute actions on the release's causal VAE grid."""
import json
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from wan_va.dataset.lerobot_action import LeRobotActionProcessor

HISTORY=64

def read(path):
    return json.loads(path.read_bytes())

class DojoDataset(torch.utils.data.Dataset):
    def __init__(self,config):
        self.config=config
        self.work=Path(os.environ['W'])
        meta=self.work/'manifest'
        self.rows=read(meta/'episodes.json')
        self.tasks=read(meta/'instructions.json')['tasks']
        self._datasets=list(self.tasks)
        self.hf_cache_hits=self.index_cache_hits=self.index_cache_misses=0
        self.empty_emb=torch.load(config.empty_emb_path,map_location='cpu',weights_only=True)
        self.processor=LeRobotActionProcessor(meta/'actions')
        self.windows=[]
        for i,row in enumerate(self.rows):
            length=1+(row['n']-1)//4
            self.windows.extend((i,s,min(s+HISTORY,length)) for s in range(max(1,length-16)))
        assert len(self.windows)==read(Path(os.environ['RUN'])/'plan.json')['windows']
        self.cache=self.work/'episode_latents'

    def __len__(self):
        return len(self.windows)

    @lru_cache(maxsize=34)
    def prefix(self,task):
        return tuple(torch.load(self.work/sub/(task+'.pt'),map_location='cpu',weights_only=True) for sub in ('text','human_latent'))

    @lru_cache(maxsize=34)
    def action_array(self,task):
        return np.load(self.work/'actions'/(task+'.npy'),mmap_mode='r')

    @lru_cache(maxsize=16)
    def payload(self,eid):
        p=torch.load(self.cache/f'{eid}.pt',mmap=True,map_location='cpu',weights_only=True)
        assert eid==p['ep'] and p['latents'].dtype==torch.bfloat16
        return p

    def before_dropout(self,idx):
        i,s,t=self.windows[idx]
        row=self.rows[i]
        p=self.payload(row['ep'])
        assert p['n']==row['n'] and p['task']==row['task']
        z=p['latents'][:,s:t]
        a,b=4*s,4*(t-1)
        raw=self.action_array(row['task'])[row['off']+a:row['off']+b]
        fields={'arm':raw[:,[0,1,2,3,4,5,7,8,9,10,11,12]],'gripper':raw[:,[6,13]]}
        values,mask,stride=self.processor.process(fields,a,np.arange(a,b+1))
        assert stride==4 and z.shape==(48,t-s,8,24)
        def pack(v):
            return torch.as_tensor(v).reshape(t-s,4,30).permute(2,0,1).unsqueeze(-1)
        text,human=self.prefix(row['task'])
        return dict(latents=z.contiguous(),icl_latents=human,text_emb=text,icl_text_emb=text,
                    actions=pack(values).float(),actions_mask=pack(mask).bool())

    def __getitem__(self,idx):
        sample=self.before_dropout(idx)
        if torch.rand(()).item()<self.config.droptext_target:
            sample['text_emb']=self.empty_emb
        return sample
