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
        if times:
            queries=[]
            for time in [times[0],times[len(times)//2],times[-1]]:
                q=int(torch.where(action&(frames==time))[0][0])
                spans=next(v for a,b,v in plan if a<=q<b)
                ids=torch.cat([torch.arange(a,b) for a,b in spans])
                seen=frames[ids][clean[ids]]
                queries.append({'action_position':int(time),'first_clean_video_position':int(seen.min()) if len(seen) else None,
                                'last_clean_video_position':int(seen.max()) if len(seen) else None,
                                'distinct_clean_video_times':len(torch.unique(seen))})
            dst.write_text(json.dumps(dict(window_size=int(window_size),observed_latent_frames=len(times),queries=queries)))
            if len(times)==64: cls.build_training_self_mask=classmethod(original)
        return plan
    backend.build_training_self_mask=classmethod(measured)
