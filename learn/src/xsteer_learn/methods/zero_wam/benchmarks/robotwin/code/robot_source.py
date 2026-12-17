"""Read each native episode with the same visual stride and EEF supervision as the paired run."""
from functools import lru_cache
import time
import tempfile
import zipfile
import io
import json
import os
from pathlib import Path
import shutil
import numpy as np
import torch
from PIL import Image
import h5py
from wan_va.dataset.lerobot_latent_dataset import LatentLeRobotDataset
from wan_va.modules.utils import load_vae

def read(path):
    return json.loads(path.read_text())

class RoboTwinEpisodes(torch.utils.data.Dataset):
    def __init__(self, config):
        self.config=config
        self.w=Path(os.environ['W'])
        self.rows=read(self.w/'manifest/episodes.json')
        self.tasks=read(self.w/'manifest/tasks.json')['tasks']
        self._datasets=list(self.tasks)
        self.index_cache_hits=self.hf_cache_hits=self.index_cache_misses=0
        self.empty_emb=torch.load(config.empty_emb_path,map_location='cpu',weights_only=True)
        self.q01=np.array(config.norm_stat['q01'])[None]
        self.q99=np.array(config.norm_stat['q99'])[None]
        self.action_processor=None
        self.cachedir=Path(os.environ['SRC'])/'robot_latents'
        self.device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
        self.vae=None

    def __len__(self):
        return len(self.rows)

    @lru_cache(maxsize=50)
    def prefix(self, task):
        return tuple(torch.load(self.w/sub/(task+'.pt'),map_location='cpu',weights_only=True)
                     for sub in ('text','human_latent'))

    @torch.inference_mode()
    def encode(self, row):
        n=row['n']
        indices=np.arange(0, 16*((n-1)//16)+1,4)
        assert len(indices)>=5 and len(indices)%4==1
        if self.vae is None:
            self.vae=load_vae(str(self.w/'model/vae'),torch.bfloat16,self.device).eval().requires_grad_(False)
        vae=self.vae
        encoded=[]
        with h5py.File(row['path'],'r') as episode:
            end=episode['endpose']
            left,right=(end[side+'_endpose'][:] for side in ('left','right'))
            poses=np.column_stack([left,end['left_gripper'][:],right,end['right_gripper'][:]]).astype('float32')
            assert poses.shape==(n+1,16) and np.isfinite(poses).all()
            for cam in ['head_camera','left_camera','right_camera']:
                jpeg=episode['observation/'+cam+'/rgb']
                assert len(jpeg)==n+1
                frames=[]
                for item in jpeg[0:int(indices[-1])+1:4]:
                    with Image.open(io.BytesIO(item.tobytes())) as image:
                        frames.append(np.array(image.convert('RGB').resize((288,224),Image.Resampling.BILINEAR)))
                pixels=torch.from_numpy(np.stack(frames)).permute(3,0,1,2)[None].to(self.device,torch.bfloat16)/127.5-1
                z=vae.encode(pixels).latent_dist.mode().float()
                mean=z.new_tensor(vae.config.latents_mean).view(1,-1,1,1,1)
                std=z.new_tensor(vae.config.latents_std).view_as(mean)
                encoded.append(((z-mean)/std)[0].to(torch.bfloat16).cpu())
        z=torch.cat(encoded,dim=-1).contiguous()
        assert z.shape==(48,(len(indices)-1)//4+1,14,54) and torch.isfinite(z).all()
        return dict(latents=z, poses=torch.from_numpy(poses), ids=torch.as_tensor(indices),id=row['id'])

    def cached(self,row):
        key=f"{row['id']:05d}"
        directory=self.cachedir/key[:2]
        # This existing cache is immutable. Decode a complete local byte stream before exposing it.
        for attempt in range(4):
            try:
                name=(directory/(key+'.ready')).read_text().strip()
                if Path(name).name!=name or not name.startswith(key+'.') or not name.endswith('.pt'):
                    raise ValueError('invalid cache marker')
                path=directory/name
                blob=path.read_bytes()
                if len(blob)!=path.stat().st_size or not blob:
                    raise OSError('short latent read')
                stream=io.BytesIO(blob)
                with zipfile.ZipFile(stream) as archive:
                    if archive.testzip() is not None: raise OSError('invalid latent CRC')
                stream.seek(0)
                payload=torch.load(stream,map_location='cpu',weights_only=True)
                if payload['id']!=row['id']:raise ValueError('wrong cached episode')
                return payload
            except (OSError,EOFError,ValueError,RuntimeError,zipfile.BadZipFile) as exc:
                if isinstance(exc,FileNotFoundError) or attempt==3: break
                time.sleep(.25*2**attempt)
        # An unreadable or missing latent can be reconstructed from that exact robot episode.
        # Stage the raw HDF5 on local scratch so h5py never seeks on the OSS mount.
        from recovery import copy_checked
        with tempfile.TemporaryDirectory(dir=self.w) as tmp:
            staged=Path(tmp)/'source.h5'
            copy_checked(Path(row['path']),staged)
            print('LATENT_REBUILT',row['id'],flush=True)
            return self.encode({**row,'path':str(staged)})

    def before_dropout(self,index):
        row=self.rows[index]
        payload=self.cached(row)
        pts=payload['poses'].numpy()
        action,mask=LatentLeRobotDataset._action_post_process(self,0,row['n'],payload['ids'].numpy(),pts[1:],pts[:-1])
        text,human=self.prefix(row['task'])
        return dict(latents=payload['latents'],icl_latents=human,actions=action,actions_mask=mask,text_emb=text,icl_text_emb=text)

    def __getitem__(self,index):
        sample=self.before_dropout(index)
        if torch.rand(()).item()<self.config.droptext_target:
            sample['text_emb']=self.empty_emb
        return sample
