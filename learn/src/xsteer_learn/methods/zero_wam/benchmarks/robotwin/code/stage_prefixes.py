import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from stage_robot import stage_view

src,work,run=[Path(os.environ[k]) for k in ('SRC','W','RUN')]
previous=Path(os.environ['PREFIX_ROOT'])/'prefixes'
prefix_root=Path(os.environ['PREFIX_ROOT'])
record=json.loads((prefix_root/'shared_text_verified.json').read_text())
spec=json.loads((work/'manifest/tasks.json').read_text())
assets=json.loads((work/'manifest/human.json').read_text())
assert set(record['tasks'])==set(assets)==set(spec['tasks']) and len(assets)==50
assert record['revision']==spec['revision']
def verify(task):
    r=record['tasks'][task]
    assert hashlib.sha256(Path(spec['tasks'][task]['human_video']).read_bytes()).hexdigest()==assets[task]['human_sha256']
    assert hashlib.sha256(spec['tasks'][task]['full_description'].encode()).hexdigest()==r['prompt_sha256']
    assert r['human_video_sha256']==assets[task]['human_sha256']
    for part in ('text','human_latent'):
        p=work/part/(task+'.pt')
        stage_view((previous/part/p.name,p))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r[part]
for part in ('text','human_latent'):(work/part).mkdir(exist_ok=True)
with ThreadPoolExecutor(4) as pool:list(pool.map(verify,assets))
if int(os.environ['NODE_RANK'])==0:
    (Path(os.environ['ATTEMPT'])/'shared_text_verified.json').write_text(json.dumps(record))
print('PREFIXES_VERIFIED',len(assets),flush=True)
