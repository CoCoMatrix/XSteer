import os
"""Freeze completed actions, all episodes, window counts, normalizers and prompts."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
root=Path(sys.argv[1]).resolve()
if not root.is_relative_to(Path(os.environ['INPUT_ROOT']).resolve()):raise ValueError(root)
m=root/'manifest';inputs=root/'inputs'
for wait in range(360):
    if (inputs/'INPUTS_COMPLETE.json').exists():break
    if (inputs/'stage_errors.json').exists():raise RuntimeError('input preparation failed; see stage_errors.json')
    time.sleep(10)
else:raise TimeoutError('input preparation')
rows=json.loads((m/'catalog.json').read_text()); audit=json.loads((m/'audit.json').read_text())
matrix=[]; episodes=[]; prompts={}; stats={}; transform={'states':[],'actions':[],'images':[]}; nwin=0
for t in rows:
    name=t['task']; prompts[name]=t['canonical_description']; rec=json.loads((inputs/'task_checks'/(name+'.json')).read_text())
    a=np.load(inputs/'actions'/(name+'.npy'),mmap_mode='r')
    assert len(a)==t['frames'] and rec['episodes'] and all(e[2]>=33 for e in rec['episodes'])
    matrix.append(a)
    for idx,off,n in rec['episodes']:
        count=1+(n-33+31)//32
        episodes.append([name,idx,off,n,count]);nwin+=count
assert len(episodes)==32043 and len(prompts)==300 and nwin==924044
# Compute exact training-population quantiles one native action dimension at a time.
bounds=[]
for dim in range(12):
    a=np.concatenate([v[:,dim] for v in matrix]); lo,hi=np.quantile(a,[.01,.99]); mn,mx=float(a.min()),float(a.max())
    if hi-lo<1e-6:lo,hi=mn,mx
    if hi-lo<1e-6:lo,hi=mn-1,mx+1
    bounds.append((float(lo),float(hi)))
for group,(start,end) in {'hand.position':(0,5),'arm.position':(5,11),'effector.position':(11,12)}.items():
    col='action.'+group; key='source_'+str(start); stats[col]={'q01':[v[0] for v in bounds[start:end]],'q99':[v[1] for v in bounds[start:end]]}
    transform['actions'].append({col:{'origin_keys':key,'absolute_value':False}})
    transform['states'].append({'observation.state.'+group:{'origin_keys':key}})
def dump(p,o):p.write_text(json.dumps(o,ensure_ascii=False,separators=(',',':')))
meta=m/'actions/meta';meta.mkdir(parents=True,exist_ok=True)
dump(meta/'action_stats.json',dict(method='abs',window_size=4,norm_stats=stats));dump(meta/'action_transform.yaml',transform)
dump(m/'episodes.json',episodes); dump(m/'instructions.json',dict(revision=audit['official_revision'],sha256=audit['official_catalog_sha256'],tasks=prompts))
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
dump(m/'READY.json',dict(tasks=len(rows),episodes=len(episodes),frames=sum(t['frames'] for t in rows),windows=nwin,steps_per_epoch=(nwin+39)//40,epochs=5,
    shared_prompt='official task-level description, verbatim before target CFG dropout',instructions_sha256=digest(m/'instructions.json'),episodes_sha256=digest(m/'episodes.json'),stats_sha256=digest(meta/'action_stats.json')))
print((m/'READY.json').read_text(),flush=True)
