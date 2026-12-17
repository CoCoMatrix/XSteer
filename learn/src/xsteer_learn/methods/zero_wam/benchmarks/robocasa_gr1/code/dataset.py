"""Full-episode GR1 latents with one human/text prefix per task."""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from action_contract import time_window

HISTORY = 64

def read(p):
    return json.loads(p.read_bytes())

class GR1Dataset(torch.utils.data.Dataset):
    def __init__(self, config):
        self.config = config
        self.work = Path(os.environ['W'])
        self.plan = read(Path(os.environ['RUN'])/'plan.json')
        self.tasks = self.plan['tasks']
        self.rows = read(self.work/'episodes.json')
        self._datasets = list(self.tasks)
        self.hf_cache_hits = self.index_cache_hits = self.index_cache_misses = 0
        self.empty_emb = torch.load(config.empty_emb_path, map_location='cpu', weights_only=True)
        norm = read(self.work/'action_stats.json')
        self.low = np.asarray(norm['q01'],np.float32)
        self.high = np.asarray(norm['q99'],np.float32)
        if self.low.shape != (29,) or self.high.shape != (29,) or np.any(self.low>self.high):
            raise ValueError('Invalid GR1 normalization')
        self.windows = []
        for i,row in enumerate(self.rows):
            n = 1+(row['n']-1)//4
            self.windows.extend((i,s,min(s+HISTORY,n)) for s in range(max(1,n-16)))
        assert len(self.windows) == self.plan['windows']
        assert len(self.rows) == len({(r['task'],r['idx']) for r in self.rows}) == self.plan['episodes']

    def __len__(self):
        return len(self.windows)

    @lru_cache(maxsize=24)
    def prefix(self, task):
        return tuple(torch.load(self.work/k/(task+'.pt'),map_location='cpu',weights_only=True)
                     for k in ('text','human_latent'))

    @lru_cache(maxsize=8)
    def payload(self, eid):
        return torch.load(self.work/'episode_latents'/f'{eid}.pt', mmap=True,
                          map_location='cpu',weights_only=True)

    def before_dropout(self, idx):
        i,s,t = self.windows[idx]
        row = self.rows[i]
        ep = self.payload(row['ep'])
        assert (ep['task'],ep['idx'],ep['n']) == (row['task'],row['idx'],row['n'])
        z = ep['latents'][:,s:t].contiguous()
        assert z.shape==(48,t-s,8,8)
        a,mask = time_window(ep['raw_actions'].numpy(),s,t,self.low,self.high)
        def pack(x):
            return torch.from_numpy(x).reshape(t-s,4,30).permute(2,0,1).unsqueeze(-1)
        text,human=self.prefix(row['task'])
        return dict(latents=z,icl_latents=human,text_emb=text,icl_text_emb=text,actions=pack(a),actions_mask=pack(mask))

    def __getitem__(self, idx):
        sample=self.before_dropout(idx)
        if torch.rand(()).item()<self.config.droptext_target:
            sample['text_emb']=self.empty_emb
        return sample
