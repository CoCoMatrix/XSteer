"""Sample only real observations and aligned actions on each platform's latent grid."""
import os
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from robot_source import RoboTwinEpisodes, LatentLeRobotDataset
from wan_va.dataset.lerobot_action import LeRobotActionProcessor

HISTORY = 64


def index_windows(lengths, min_frames):
    # Retain every short trajectory, and the real end of each long trajectory.
    return [(i, s, min(t, s + HISTORY)) for i, t in enumerate(lengths)
            for s in range(max(1, t - min_frames + 1))]


class LiberoDataset(torch.utils.data.Dataset):
    def __init__(self, config):
        self.config = config
        work = Path(os.environ['W'])
        self.rows = json.loads((work/'manifest/pairs.json').read_bytes())
        self.tasks = [x['task'] for x in json.loads((work/'manifest/tasks.json').read_bytes())]
        self._datasets = self.tasks
        self.index_cache_hits = self.index_cache_misses = self.hf_cache_hits = 0
        self.human = {task: torch.load(work/'human'/f'h{i}.pt', weights_only=True)
                      for i, task in enumerate(self.tasks)}
        self.text = torch.load(work/'libero_tasks.pt', weights_only=True)
        self.empty_emb = torch.load(config.empty_emb_path, weights_only=True)
        self.processor = LeRobotActionProcessor(work/'actions')
        self.cache = Path(os.environ['RUN'])/'episode_latents'
        self.windows = index_windows([1+(r['frames']-1)//4 for r in self.rows], 17)
        assert len(self.tasks)==40 and len(self.rows)==2000 and set(self.text)==set(self.human)

    def __len__(self):
        return len(self.windows)

    @lru_cache(maxsize=4)
    def payload(self, i):
        p = torch.load(self.cache/f'{i:04}.pt', map_location='cpu', weights_only=True)
        assert p['id']==i and p['task']==self.rows[i]['task'] and p['episode']==self.rows[i]['episode']
        return p

    def before_dropout(self, idx):
        i, start, end = self.windows[idx]
        r = self.rows[i]
        p = self.payload(i)
        z = p['latents'][:,start:end].contiguous()
        a, b = start*4, (end-1)*4
        actions = p['actions'][a+1:b+1].numpy()
        x, mask, unit = self.processor.process({'arm':actions[:,:6],'gripper':actions[:,6:7]},
                                               a, np.arange(a, b+1))
        assert unit==4 and z.shape==(48,end-start,8,16)
        def pack(v):
            return torch.as_tensor(v).reshape(end-start,4,30).permute(2,0,1).unsqueeze(-1)
        text = self.text[r['task']]
        return dict(latents=z, actions=pack(x).float(), actions_mask=pack(mask).bool(),
                    icl_latents=self.human[r['task']], text_emb=text, icl_text_emb=text)

    def __getitem__(self, idx):
        s = self.before_dropout(idx)
        if torch.rand(()).item() < self.config.droptext_target:
            s['text_emb'] = self.empty_emb
        return s


class RobotDataset(RoboTwinEpisodes):
    def __init__(self, config):
        super().__init__(config)
        self.windows = index_windows([1+(r['n']-1)//16 for r in self.rows], 11)
        assert len(self.rows)==27225 and len(self.tasks)==50

    def __len__(self):
        return len(self.windows)

    def before_dropout(self, idx):
        i, start, end = self.windows[idx]
        row = self.rows[i]
        p = self.cached(row)
        a, b = start*16, (end-1)*16
        ids = p['ids'][start*4:(end-1)*4+1].numpy()
        assert ids[0]==a and ids[-1]==b and len(ids)==4*(end-start-1)+1
        pose = p['poses'].numpy()
        act, mask = LatentLeRobotDataset._action_post_process(self,a,b,ids,pose[a+1:b+1],pose[a:b])
        z = p['latents'][:,start:end].contiguous()
        assert z.shape[1]==act.shape[1]==end-start and act.shape[2]==16
        text,human = self.prefix(row['task'])
        return dict(latents=z, actions=act, actions_mask=mask, icl_latents=human,
                    text_emb=text,icl_text_emb=text)
