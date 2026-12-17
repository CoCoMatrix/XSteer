"""Copy a verified parent checkpoint once per host for local random-access DCP restore."""
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch.distributed.checkpoint as dcp
from recovery import copy_checked

run=Path(os.environ['RUN'])
attempt=Path(os.environ['ATTEMPT'])
gate=json.loads((attempt/'release.json').read_bytes())
step,epoch=gate['step'],gate['epoch']
src=Path(gate['checkpoint']); assert src.parent in (run/'checkpoints',run/'handoffs')
dst=Path(os.environ['LOCAL_CHECKPOINT'])
dst.mkdir()
for key in ('COMPLETE.json','.metadata'):
    copy_checked(src/key,dst/key)
marker=json.loads((dst/'COMPLETE.json').read_bytes())
assert (marker['step'],marker['epoch'])==(step,epoch) and marker['world'] in (40,56,80)
metadata=dcp.FileSystemReader(dst).read_metadata()
bounds={}
for item in metadata.storage_data.values():
    name=item.relative_path
    assert Path(name).name==name
    bounds[name]=max(bounds.get(name,0),item.offset+item.length)
assert marker['shards']==len(bounds)
names=sorted(bounds)+[f'rank-{i:02d}-rng.pt' for i in range(marker['world'])]
sizes={name:(src/name).stat().st_size for name in names}
assert all(sizes[name]>=end>0 for name,end in bounds.items())
assert min(sizes.values())>0 and shutil.disk_usage(dst).free>sum(sizes.values())+2**30
def copy(name):
    return name,copy_checked(src/name,dst/name,sizes[name])
with ThreadPoolExecutor(max_workers=4) as pool:
    hashes=dict(pool.map(copy,names))
digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
(dst/'fingerprint').write_text(digest)
(attempt/'receipts'/('staged-node-'+os.environ['NODE_RANK']+'.json')).write_text(
    json.dumps(dict(epoch=epoch,step=step,files=len(names),bytes=sum(sizes.values()),sha256=digest)))
