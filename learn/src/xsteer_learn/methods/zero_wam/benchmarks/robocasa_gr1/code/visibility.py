"""Measure actual action query visibility in the first full-length batch seen on rank zero."""
import json
from pathlib import Path
import torch

def attach(module,root):
    backend=module.ICLAttentionBackend
    original=backend.build_training_self_mask.__func__
    dst=Path(root)/'receipts'/'actual-mask.json'
    def measured(cls,seq_ids,frame_ids,noise_ids,type_ids,icl_ids,window_size,device,compile_mask=True):
        args=(seq_ids,frame_ids,noise_ids,type_ids,icl_ids,window_size,device,compile_mask)
        plan=original(cls,*args)
        seq,frames,noise,types,icl=[v.cpu() for v in args[:5]]
        target=(seq==0)&(icl==0)
        action=target&(types==1)&(noise==0)
        clean=target&(types==0)&(noise==1)
        times=torch.unique(frames[action]).tolist()
        patches_per_latent = (8//2)*(8//2)
        latent_frames, remainder = divmod(int(clean.sum()), patches_per_latent)
        assert remainder == 0
        if times:
            queries=[]
            for time in [times[0],times[len(times)//2],times[-1]]:
                q=int(torch.where(action&(frames==time))[0][0])
                spans=next(v for a,b,v in plan if a<=q<b)
                ids=torch.cat([torch.arange(a,b) for a,b in spans])
                seen=frames[ids][clean[ids]]
                queries.append({'action_position':int(time),'first_clean_video_position':int(seen.min()) if len(seen) else None,
                                'last_clean_video_position':int(seen.max()) if len(seen) else None,
                                'visible_robot_latents':len(seen)//patches_per_latent, 'distinct_clean_video_chunks':len(torch.unique(seen))})
            dst.write_text(json.dumps(dict(window_size=int(window_size),observed_latent_frames=latent_frames,queries=queries)))
            if latent_frames==64:
                assert queries[-1]['visible_robot_latents']==64
                cls.build_training_self_mask=classmethod(original)
        return plan
    backend.build_training_self_mask=classmethod(measured)
