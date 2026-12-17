import os
"""Compare raw episode identities with the paired set and calculate the real training budget."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import math
import sys

OLD=Path(os.environ['INPUT_ROOT'])
META=OLD/'manifest'

def read(p): return json.loads(p.read_bytes())

def main():
    release=read(META/'READY.json')
    root=Path(release['robot_root'])
    catalog=read(META/'catalog.json')
    rows=read(META/'episodes.json')
    info=read(root/'meta/info.json')
    tasks=read(OLD/'metadata/task-names.json')
    official=[json.loads(line) for line in (root/'meta/tasks.jsonl').read_text().splitlines()]
    name={t['task']:tasks[t['task_index']] for t in official}
    actual={r['episode_index']:(name[r['tasks'][0]],r['length']) for r in map(json.loads,(root/'meta/episodes.jsonl').read_text().splitlines())}
    accepted={e['ep']:(e['task'],e['n']) for e in rows}
    assert info['splits']=={'train':'0:3500'} and len(actual)==3500 and len(accepted)==len(rows)==3400
    assert accepted=={i:r for i,r in actual.items() if r[0]!='dlc'}
    assert set(p.stem for p in Path(release['human_root']).glob('*.mp4'))=={r['task'] for r in catalog}
    def check(r):
        return (r['task'],hashlib.sha256(Path(r['human']).read_bytes()).hexdigest())
    with ThreadPoolExecutor(8) as pool: hashes=dict(pool.map(check,catalog))
    changed=[r['task'] for r in catalog if hashes[r['task']]!=r['human_sha256']]
    histogram=Counter(); totals=Counter()
    for e in rows:
        t=1+(e['n']-1)//4
        for s in range(max(1,t-17+1)): histogram[min(64,t-s)]+=1;totals[e['task']]+=1
    count=sum(histogram.values())
    def quantile(q):
        return next(t for t in sorted(histogram) if sum(v for k,v in histogram.items() if k<=t)>=math.ceil(count*q))
    print(json.dumps(dict(source=release['robot_release'],manifest_sha256=hashlib.sha256((META/'episodes.json').read_bytes()).hexdigest(),official_episodes=len(actual),official_raw_frames=info['total_frames'],paired_tasks=len(catalog),paired_episodes=len(rows),raw_frames=sum(e['n'] for e in rows),excluded_ids=sorted(set(actual)-set(accepted)),excluded_task='dlc',per_task_windows=totals,frames_hist=histogram,latent_quantiles=[quantile(q) for q in [.1,.5,.9,1]],windows=count,steps_per_epoch=math.ceil(count/40),total_steps=10*math.ceil(count/40),epochs=10,units_per_latent=4,history=64,stride_raw=4,fps=info['fps'],changed_human_files=changed,human_sha256=hashes,supervised_real_actions_per_epoch=sum((t-1)*4*n for t,n in histogram.items()),official_instruction_revision=read(META/'instructions.json')['revision']),indent=2))
if __name__=='__main__': main()
