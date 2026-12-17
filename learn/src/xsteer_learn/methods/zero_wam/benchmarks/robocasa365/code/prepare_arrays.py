import os
"""Read RoboCasa release actions intact. Stage only inside the experiment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,json,hashlib,traceback
import numpy as np
import pyarrow.parquet as pq
import cv2

root=Path(sys.argv[1]).resolve()
if not root.is_relative_to(Path(os.environ['INPUT_ROOT']).resolve()):raise ValueError(root)
catalog=json.loads((root/'manifest/catalog.json').read_text())
out=root/'inputs'
for sub in ('actions','human_rgb','task_checks'): (out/sub).mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(1)

def stage(t):
    name=t['task']; check=out/'task_checks'/(name+'.json')
    if check.is_file(): return
    # Decode in source time order. Include first and final frame.
    cap=cv2.VideoCapture(t['human']); nr=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); assert nr>=33,(name,nr)
    targets=np.linspace(0,nr-1,33,dtype=int).tolist(); rgb=[]
    for i in range(nr):
        ok,f=cap.read()
        if not ok:raise ValueError((name,'frame',i,nr))
        if i in targets: rgb.append(cv2.cvtColor(cv2.resize(f,(128,128),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
    cap.release();assert len(rgb)==33
    hp=out/'human_rgb'/(name+'.npy')
    np.save(hp,np.stack(rgb))
    actions=np.empty((t['frames'],12),np.float32);off=0
    ep_info=[];raw_root=Path(t['robot_root'])
    for ep in t['episodes']:
        i,n=ep['episode_index'],ep['length']
        p=raw_root/t['data_path'].format(episode_chunk=i//t['chunks_size'],episode_index=i)
        tab=pq.read_table(p,columns=['action','frame_index','episode_index'],use_threads=False)
        assert len(tab)==n and np.array_equal(tab['frame_index'].to_numpy(),np.arange(n)) and np.all(tab['episode_index'].to_numpy()==i),(name,i)
        col=tab['action'].combine_chunks()
        a=col.flatten().to_numpy(zero_copy_only=False).reshape(n,12)
        assert a.shape==(n,12) and np.isfinite(a).all(),(name,i)
        actions[off:off+n]=a;ep_info.append([i,off,n]);off+=n
    assert off==len(actions)
    ap=out/'actions'/(name+'.npy');np.save(ap,actions)
    assert np.load(ap,mmap_mode='r').shape==(off,12)
    rec=dict(task=name,episodes=ep_info,frames=off,min=actions.min(0).tolist(),max=actions.max(0).tolist(),
        human_frames=nr,human_rgb_shape=[33,128,128,3],human_sha256=t['human_sha256'],
        action_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),source=str(raw_root))
    check.write_text(json.dumps(rec))
    print('READY',name,len(ep_info),off,flush=True)

if __name__=='__main__':
    if len(sys.argv)>2:catalog=[t for t in catalog if t['task'] in set(sys.argv[2:])]
    failures=[]
    def guarded(t):
        try:stage(t)
        except Exception as e:
            print('FAILED',t['task'],str(e),flush=True);return (t['task'],traceback.format_exc())
    with ThreadPoolExecutor(8) as ex:
        for result in ex.map(guarded,catalog):
            if result:failures.append(result)
    if failures:
        (out/'stage_errors.json').write_text(json.dumps(failures,indent=1));raise SystemExit(1)
    if len(catalog)==300:
        (out/'INPUTS_COMPLETE.json').write_text(json.dumps(dict(tasks=300,frames=sum(t['frames'] for t in catalog))))
