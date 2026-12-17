"""Read immutable artifacts through verified local copies and restore the epoch boundary."""
import hashlib
import io
import json
import math
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict


def copy_checked(src, dst, expected=None):
    tmp = dst.with_suffix(dst.suffix + '.partial')
    for attempt in range(5):
        try:
            size = src.stat().st_size if expected is None else expected
            digest = hashlib.sha256()
            with src.open('rb') as reader, tmp.open('wb') as writer:
                while chunk := reader.read(4 << 20):
                    writer.write(chunk)
                    digest.update(chunk)
            if tmp.stat().st_size != size or size == 0:
                raise OSError(f'incomplete {src.name}, expected {size} bytes')
            tmp.replace(dst)
            return digest.hexdigest()
        except OSError:
            tmp.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def stage_checkpoint():
    src, dst = (Path(os.environ[key]) for key in ('PARENT_CHECKPOINT', 'LOCAL_CHECKPOINT'))
    dst.mkdir(exist_ok=False)
    copy_checked(src/'COMPLETE.json', dst/'COMPLETE.json')
    assert json.loads((dst/'COMPLETE.json').read_text()) == dict(step=426, epoch=1, world=64, shards=64)
    copy_checked(src/'.metadata', dst/'.metadata')
    metadata = dcp.FileSystemReader(dst).read_metadata()
    sizes = {}
    for piece in metadata.storage_data.values():
        name = piece.relative_path
        assert Path(name).name == name
        sizes[name] = max(sizes.get(name, 0), piece.offset + piece.length)
    assert len(sizes) == 64
    if shutil.disk_usage(dst).free < sum(sizes.values()) + (1 << 30):
        raise OSError('insufficient local checkpoint staging space')
    names = sorted(sizes) + [f'rank-{i:02d}-rng.pt' for i in range(64)]
    def stage(name):
        return name, copy_checked(src/name, dst/name, sizes.get(name))
    with ThreadPoolExecutor(4) as pool:
        hashes = dict(pool.map(stage,names))
    manifest = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    (dst/'digest').write_text(manifest)
    print('CHECKPOINT_STAGED',len(names),sum(sizes.values()),manifest,flush=True)


def restore(trainer,rank,group):
    local = Path(os.environ['LOCAL_CHECKPOINT'])
    model, optim = get_state_dict(trainer.transformer,trainer.optimizer)
    metadata=dcp.FileSystemReader(local).read_metadata()
    saved={}
    for path in metadata.planner_data.values():
        if list(path[:2])==['optimizer','state']:
            saved.setdefault(path[2],set()).add(path[3])
    if len(saved)!=1680 or set(model)!={key[6:] for key in metadata.state_dict_metadata if key.startswith('model.')}:
        raise ValueError('Parent model or optimizer registry differs from the verified generation')
    if set(saved)-set(optim['state']): raise ValueError('Missing destination Adam parameters')
    absent=set(optim['state'])-set(saved)
    for name in absent: del optim['state'][name]
    for name,keys in saved.items():
        assert keys=={'step','exp_avg','exp_avg_sq'}==set(optim['state'][name]),name
    state = {'model':model,'optimizer':optim}
    dcp.load(state,checkpoint_id=local,process_group=group)
    # DCP's optimizer adapter addresses all requires_grad parameters, even ones with
    # no Adam history. An empty mapping preserves native Adam's lazy initialization.
    for name in absent: optim['state'][name]={}
    incompatible = set_state_dict(trainer.transformer, trainer.optimizer, model_state_dict=model,optim_state_dict=optim)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys
    del state, model, optim
    old = torch.load(local/f'rank-{rank%64:02d}-rng.pt',map_location='cpu',weights_only=False)
    assert old['step']==426 and old['epoch']==1
    trainer.lr_scheduler.load_state_dict(old['lr_scheduler'])
    assert trainer.lr_scheduler.last_epoch==426
    assert min(old['committed'],426)>0 and 0 < trainer.optimizer.param_groups[0]['lr']
    state_steps = {int(s['step'].item()) for s in trainer.optimizer.state.values() if 'step' in s}
    assert state_steps and min(state_steps)>0 and max(state_steps)==old['committed'],state_steps
    empty=[param for param, state in trainer.optimizer.state.items() if not state]
    for param in empty: del trainer.optimizer.state[param]
    assert len(trainer.optimizer.state)==len(saved)
    if rank==0: print('DCP_ADAM_RESTORED',len(saved),'no_history',len(absent),'step_range',min(state_steps),max(state_steps),flush=True)
    moment = next(s for s in trainer.optimizer.state.values() if 'exp_avg' in s and 'exp_avg_sq' in s)
    assert moment['exp_avg'].numel() and moment['exp_avg_sq'].numel()
    if rank < 64:
        torch.set_rng_state(old['cpu']); torch.cuda.set_rng_state(old['ppu']); random.setstate(old['python'])
    else:
        torch.manual_seed(1426000+rank); random.seed(1426000+rank)
    trainer.step = old['step']
    return old['committed']


def epoch_batches(dataset, epoch, rank, world, batch_size=64):
    # Same ordering as native DistributedSampler(seed=42) before striding by rank.
    generator=torch.Generator().manual_seed(42+epoch)
    indices=torch.randperm(len(dataset),generator=generator).tolist()
    for start in range(0,len(indices),batch_size):
        block=indices[start:start+batch_size]
        passes=math.ceil(len(block)/world)
        def microbatches(block=block,passes=passes):
            for micro in range(passes):
                lane=micro*world+((rank+start//batch_size)%world if world>batch_size else rank)
                index = block[lane] if lane<len(block) else block[rank%len(block)]
                sample=torch.utils.data.default_collate([dataset[index]])
                yield micro,sample,(world*passes/len(block) if lane<len(block) else 0.)
        yield len(block),passes,microbatches()

if __name__=='__main__':
    stage_checkpoint()
