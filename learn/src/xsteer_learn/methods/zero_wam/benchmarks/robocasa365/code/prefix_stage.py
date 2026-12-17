"""Each task is assigned to one publisher. Each pod verifies both prefix caches."""
import oss_retry  # noqa: F401
import gc,hashlib,json,os,shutil,time
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from wan_va.modules.utils import load_text_encoder,load_tokenizer,load_vae
from wan_va.wan_va_server import VA_Server
from data_path import encode,read,sha

src=Path(os.environ['SRC']);w=Path(os.environ['W']);model=Path(os.environ['MODEL'])
node=int(os.environ['NODE_RANK']);pods=int(os.environ['PODS']); shared=src/'prefixes'
def wait_file(path):
    deadline=time.monotonic()+5400
    while True:
        try:return read(path)
        except (ValueError,OSError):
            if time.monotonic()>deadline:raise TimeoutError(path)
            time.sleep(4)
def publish(value,target):
    tmp=w/'publishing.pt';torch.save(value,tmp);shutil.copyfile(tmp,target)
    a=sha(tmp);assert sha(target)==a
    return a
def stage():
    ready=read(w/'manifest/READY.json'); specs=read(w/'manifest/instructions.json')
    assert sha(w/'manifest/instructions.json')==ready['instructions_sha256']
    names=sorted(specs['tasks']); assert len(names)==300
    owned=names[node::pods]
    for part in ['text','human_latent']:
        (shared/part).mkdir(parents=True,exist_ok=True);(w/part).mkdir(exist_ok=True)
    records={}
    ctx=SimpleNamespace(device=torch.device('cuda:0'),dtype=torch.bfloat16)
    ctx.tokenizer=load_tokenizer(str(model/'tokenizer'));ctx.text_encoder=load_text_encoder(str(model/'text_encoder'),ctx.dtype,ctx.device).eval()
    empty=torch.load(w/'repo/wan_va/assets/empty_text_emb.pt',map_location='cpu',weights_only=True)
    with torch.inference_mode():
        for k in owned:
            text=specs['tasks'][k];v=VA_Server._get_t5_prompt_embeds(ctx,text)[0].cpu().contiguous()
            assert v.shape==(512,4096) and v.dtype==torch.bfloat16 and torch.isfinite(v).all() and not torch.equal(v,empty)
            records[k]={'prompt_sha256':hashlib.sha256(text.encode()).hexdigest(),'text':publish(v,shared/'text'/(k+'.pt'))}
    del ctx;gc.collect();torch.cuda.empty_cache()
    vae=load_vae(str(model/'vae'),torch.bfloat16,'cuda:0').eval().requires_grad_(False)
    for k in owned:
        rgb=np.load(src/'inputs/human_rgb'/(k+'.npy'))
        records[k]['human_latent']=publish(encode(vae,[rgb],'cuda:0'),shared/'human_latent'/(k+'.pt'))
    del vae;torch.cuda.empty_cache()
    (shared/f'part-{node}.json').write_text(json.dumps(records))
    all_records={}
    for i in range(pods):
        r=wait_file(shared/f'part-{i}.json');assert not (set(r)&set(all_records));all_records.update(r)
    assert set(names)==set(all_records)
    (w/'actions').mkdir(exist_ok=True)
    def local(k):
        for part in ['text','human_latent']:
            dest=w/part/(k+'.pt');shutil.copyfile(shared/part/(k+'.pt'),dest);assert sha(dest)==all_records[k][part]
        shutil.copyfile(src/'inputs/actions'/(k+'.npy'),w/'actions'/(k+'.npy'))
    with ThreadPoolExecutor(6) as ex:list(ex.map(local,names))
    if node==0:(src/'shared_text_verified.json').write_text(json.dumps(dict(revision=specs['revision'],tasks=300,pre_dropout='same tensor on both branches',records=all_records)))
    print('PREFIXES_VERIFIED',node,len(names),flush=True)
if __name__=='__main__':stage()
