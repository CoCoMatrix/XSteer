import os
"""Join release metadata by task and preserve the original per-episode language."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import subprocess

RAW = Path(os.environ['ROBOT_DATA'])
HUMAN = Path(os.environ['HUMAN_ROOT'])
PREVIEWS = Path(os.environ['PREVIEW_ROOT'])
OFFICIAL = Path(os.environ['OFFICIAL_REPO'])
REVISION = 'be22d659b02db8f6d7f3a3c3edc742934fdcbaae'
DOC = 'docs/composite_tasks/task_attributes.json'
CAMS = ['observation.images.robot0_agentview_left','observation.images.robot0_agentview_right','observation.images.robot0_eye_in_hand']

def load(path):return json.loads(path.read_text())
def lines(path):return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=1)+'\n')
def sha(data):return hashlib.sha256(data).hexdigest()

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('output', type=Path)
    destination=arg.parse_args().output.resolve()
    if not destination.is_relative_to(Path(os.environ['INPUT_ROOT']).resolve()):raise ValueError(destination)
    destination.mkdir(parents=True,exist_ok=True)
    raw=subprocess.check_output(['git','--git-dir='+str(OFFICIAL/'.git'),'show',REVISION+':'+DOC])
    descriptions={x['name']:x['description'] for x in json.loads(raw)['tasks'] if x.get('description')}
    paths=sorted([*RAW.joinpath('atomic').iterdir(),*RAW.joinpath('composite').iterdir()])
    names={d.name for d in paths}
    assert len(names)==len(paths)==300
    assert names=={d.stem for d in HUMAN.glob('*.mp4')}=={d.stem for d in PREVIEWS.glob('*.mp4')}
    def task(p):
        name=p.name; roots=sorted(p.glob('*/lerobot/meta/info.json'))
        if len(roots)!=1:raise RuntimeError((name,len(roots)))
        root=roots[0].parents[1];meta=root/'meta';info=load(roots[0]);episodes=lines(meta/'episodes.jsonl')
        modality=load(meta/'modality.json')['action']
        assert [(modality[k]['start'],modality[k]['end']) for k in ('base_motion','control_mode','end_effector_position','end_effector_rotation','gripper_close')]==[(0,4),(4,5),(5,8),(8,11),(11,12)]
        assert info['features']['action']['shape']==[12] and all(k in info['features'] for k in CAMS)
        assert len(episodes)==info['total_episodes'] and len({e['episode_index'] for e in episodes})==len(episodes)
        assert sum(e['length'] for e in episodes)==info['total_frames']
        ep0=episodes[0]['episode_index'];chunk=ep0//info['chunks_size']
        samplefiles=[root/info['data_path'].format(episode_chunk=chunk,episode_index=ep0),*[root/info['video_path'].format(episode_chunk=chunk,episode_index=ep0,video_key=k) for k in CAMS]]
        assert all(f.is_file() and f.stat().st_size>0 for f in samplefiles),str(root)
        human=HUMAN/(name+'.mp4'); md=load(HUMAN/(name+'.json'))
        assert human.stat().st_size>0 and Path(md['source_video']).stem==name
        actual=sha(human.read_bytes())
        if actual!=md['video_sha256']:raise ValueError('human hash '+name)
        descriptions_seen=sorted(set(s for e in episodes for s in e['tasks']))
        # Some releases keep the task class name as a sentinel in tasks.jsonl.
        return dict(task=name,robot_root=str(root),human=str(human),human_sha256=actual,
            human_source_episode=md.get('episode'),human_source_preview=md['source_video'],canonical_description=descriptions.get(name),
            episode_descriptions=descriptions_seen,episodes=episodes,frames=info['total_frames'],fps=info['fps'],chunks_size=info['chunks_size'],
            data_path=info['data_path'],video_path=info['video_path'],sample_paths=list(map(str,samplefiles)))
    with concurrent.futures.ThreadPoolExecutor(12) as executor: tasks=list(executor.map(task,paths))
    missing=[t['task'] for t in tasks if not t['canonical_description']]
    multi=[t['task'] for t in tasks if len(t['episode_descriptions'])>1]
    literal=[t['task'] for t in tasks if re.search(r'[{}\[\]]',t['canonical_description'] or '')]
    report=dict(official_revision=REVISION,official_catalog=DOC,official_catalog_sha256=sha(raw),tasks=len(tasks),human_videos=len(tasks),
        robot_episodes=sum(len(t['episodes']) for t in tasks),robot_frames=sum(t['frames'] for t in tasks),multiple_episode_instructions=len(multi),
        multiple_instruction_tasks=multi,missing_task_descriptions=missing,task_descriptions_with_placeholders=literal,
        example={t['task']:{'task_description':t['canonical_description'],'episode_examples':t['episode_descriptions'][:4]} for t in tasks if t['task'] in ('CloseMicrowave','AdjustToasterOvenTemperature','PickPlaceCounterToCabinet')})
    write(destination/'catalog.json',tasks);write(destination/'audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['multiple_instruction_tasks','task_descriptions_with_placeholders']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
