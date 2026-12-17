"""One visual and language prefix per task; every recorded robot episode is used."""
import bisect,hashlib,json,os,subprocess
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
import numpy as np
import torch
from wan_va.dataset.lerobot_action import LeRobotActionProcessor
from wan_va.modules.utils import load_vae

CAMS=['observation.images.robot0_agentview_left','observation.images.robot0_agentview_right','observation.images.robot0_eye_in_hand']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def rgb_window(f,first,fps):
    # ossfs on DLC intermittently returns EFAULT ("Bad address") on open/read; retry.
    import time
    for i in range(10):
        try:return _rgb_window(f,first,fps)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired,ValueError,OSError) as e:
            if i==9:raise
            print('READ_RETRY',i,str(f),type(e).__name__,flush=True);time.sleep(min(60,3*(i+1)))

def _rgb_window(f,first,fps):
    cmd=[os.environ['FFMPEG'],'-nostdin','-loglevel','error','-threads','1','-ss',f'{first/fps:.9f}','-i',str(f),'-an','-filter_threads','1','-vf','scale=128:128:flags=area','-frames:v','33','-threads','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    data=subprocess.run(cmd,check=True,stdout=subprocess.PIPE,timeout=180).stdout
    if len(data)!=33*128*128*3:raise ValueError((str(f),first,len(data)))
    return np.frombuffer(data,np.uint8).reshape(33,128,128,3)

@torch.inference_mode()
def encode(vae,views,device):
    x=torch.from_numpy(np.stack(views)).to(device=device,dtype=torch.bfloat16).permute(0,4,1,2,3)/127.5-1
    z=vae.encode(x).latent_dist.mode().float()
    mean=z.new_tensor(vae.config.latents_mean).reshape(1,-1,1,1,1);std=z.new_tensor(vae.config.latents_std).reshape_as(mean)
    z=((z-mean)/std).to(torch.bfloat16).cpu()
    assert z.shape==(len(views),48,9,8,8) and torch.isfinite(z).all()
    return torch.cat(list(z),dim=-1).contiguous()

class RoboCasaWindows(torch.utils.data.Dataset):
    def __init__(self,config):
        self.w=Path(os.environ['W']);self.src=Path(os.environ['SRC']);meta=self.w/'manifest'
        self.rows=read(meta/'episodes.json');self.by_task={d['task']:d for d in read(meta/'catalog.json')}
        self.keys=list(self.by_task);self.ends=list(accumulate(r[4] for r in self.rows))
        self.textdir=self.w/'text';self.hdir=self.w/'human_latent'
        self.processor=LeRobotActionProcessor(meta/'actions');self.empty=torch.load(config.empty_emb_path,map_location='cpu',weights_only=True)
        self.drop=config.droptext_target;self.device=torch.device('cuda',int(os.environ['LOCAL_RANK']));self.vae=None
        self.cache=self.src/'robot_latents'
        self._datasets=self.keys;self.index_cache_hits=self.hf_cache_hits=self.index_cache_misses=0
        assert self.ends[-1]==read(meta/'READY.json')['windows'] and len(self.by_task)==300
    def __len__(self):return self.ends[-1]
    @lru_cache(maxsize=20)
    def prefix(self,k):
        t=torch.load(self.textdir/(k+'.pt'),map_location='cpu',weights_only=True)
        h=torch.load(self.hdir/(k+'.pt'),map_location='cpu',weights_only=True)
        return t,h
    @lru_cache(maxsize=16)
    def actions(self,k):return np.load(self.w/'actions'/(k+'.npy'),mmap_mode='r')
    def __getitem__(self,index):
        row=bisect.bisect_right(self.ends,index)
        task,ep,off,n,count=self.rows[row];win=index-(self.ends[row]-count);start=min(win*32,n-33)
        ts,human=self.prefix(task);target=ts
        assert torch.equal(target,ts)
        if torch.rand(()).item()<self.drop:target=self.empty
        t=self.by_task[task]; p=self.cache/task/f'e{ep:05d}'/f'w{win:04d}.pt'
        robot=None
        try:
            if p.is_file():
                robot=torch.load(p,map_location='cpu',weights_only=True)
                if tuple(robot.shape)!=(48,9,8,24):robot=None
        except Exception:robot=None
        if robot is None:
            root=Path(t['robot_root']);views=[rgb_window(root/t['video_path'].format(video_key=c,episode_index=ep,episode_chunk=ep//t['chunks_size']),start,t['fps']) for c in CAMS]
            if self.vae is None:self.vae=load_vae(str(Path(os.environ['MODEL'])/'vae'),torch.bfloat16,self.device).eval().requires_grad_(False)
            robot=encode(self.vae,views,self.device)
            # All ranks sample distinct windows within an epoch. DistributedSampler pads
            # only the last batch with windows already materialized at epoch start.
            try:
                p.parent.mkdir(parents=True,exist_ok=True)
                tmp=self.w/f"window-{os.environ['RANK']}.pt"
                torch.save(robot,tmp)
                import shutil
                part=p.with_suffix(f".part{os.environ['RANK']}")
                shutil.copyfile(tmp,part);os.replace(part,p)
            except OSError as e:print('CACHE_SKIP',p,repr(e),flush=True)
        assert robot.shape==(48,9,8,24)
        a=self.actions(task)[off+start:off+start+33]
        v={'source_0':a[:,:5],'source_5':a[:,5:11],'source_11':a[:,11:12]}
        action,mask,stride=self.processor.process(v,start,np.arange(start,start+33))
        assert stride==4
        return dict(latents=robot,icl_latents=human,text_emb=target,icl_text_emb=ts,
                    actions=torch.from_numpy(action.astype('float32')).reshape(9,4,30).permute(2,0,1).unsqueeze(-1),
                    actions_mask=torch.from_numpy(mask).reshape(9,4,30).permute(2,0,1).unsqueeze(-1))
