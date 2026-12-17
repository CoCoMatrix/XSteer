"""Commit a portable optimizer boundary after an explicit scale request."""
import hashlib
import itertools
import json
import os
import random
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict
from length_batches import global_batches
from topology import placement


def requested(rank, group):
    signal = torch.tensor([False], dtype=torch.bool)
    if rank == 0:
        signal[0] = (Path(os.environ['ATTEMPT']) / 'scale-request.json').is_file()
    dist.broadcast(signal, src=0, group=group)
    return bool(signal.item())


def prefix_blocks(dataset, epoch, cursor):
    lengths = [end-start for _,start,end in dataset.windows]
    return itertools.islice(global_batches(lengths, epoch, 40), cursor)


def resume_prefix(dataset, epoch, cursor, rank, world):
    slot, _, lane = placement(rank, world)
    if not cursor or lane:
        return []
    return [batch[slot] for batch in prefix_blocks(dataset,epoch,cursor) if slot < len(batch)]


def prove_coverage(dataset, epoch, cursor, rank, world, group):
    lanes=[None]*world
    dist.all_gather_object(lanes, dataset.consumed_indices, group=group)
    actual=sorted(idx for lane in lanes for idx in lane)
    expected=sorted(idx for batch in prefix_blocks(dataset,epoch,cursor) for idx in batch)
    if actual != expected or len(set(actual)) != len(actual):
        raise RuntimeError('Consumed prefix differs from the immutable epoch order')
    return {'cursor':cursor,'windows':len(actual),'sha256':hashlib.sha256(json.dumps(actual).encode()).hexdigest()}


def save_generation(trainer,run,work,directory,rank,local,world,group,epoch,cursor,committed,coverage):
    if (directory/'COMPLETE.json').exists():
        raise FileExistsError(directory)
    local_dir=work/('handoff-'+directory.name)
    local_dir.mkdir(exist_ok=True)
    model,opt=get_state_dict(trainer.transformer,trainer.optimizer)
    dcp.save({'model':model,'optimizer':opt},checkpoint_id=local_dir,process_group=group)
    del model,opt
    directory.mkdir(parents=True,exist_ok=True)
    state=dict(cpu=torch.get_rng_state(),ppu=torch.cuda.get_rng_state(local),python=random.getstate(),
               lr_scheduler=trainer.lr_scheduler.state_dict(),step=trainer.step,epoch=epoch,cursor=cursor,committed=committed)
    torch.save(state, directory/f'rank-{rank:02d}-rng.pt')
    dist.barrier(group=group)
    if local==0:
        for src in local_dir.iterdir():
            dst=directory/src.name
            shutil.copyfile(src,dst)
            if dst.stat().st_size!=src.stat().st_size: raise IOError(dst)
    dist.barrier(group=group)
    if rank==0:
        meta=dcp.FileSystemReader(directory).read_metadata()
        bounds={}
        for item in meta.storage_data.values():
            name=item.relative_path
            assert Path(name).name==name
            bounds[name]=max(bounds.get(name,0),item.offset+item.length)
        assert bounds and all((directory/k).stat().st_size>=v>0 for k,v in bounds.items())
        assert all((directory/f'rank-{i:02d}-rng.pt').stat().st_size for i in range(world))
        shutil.copyfile(run/'inference_contract.json',directory/'inference_contract.json')
        (directory/'coverage.json').write_text(json.dumps(coverage))
        row=dict(step=trainer.step,epoch=epoch,world=world,shards=len(bounds),cursor=cursor,committed=committed,coverage=coverage)
        tmp=directory/'COMPLETE.pending'
        tmp.write_text(json.dumps(row)); os.replace(tmp,directory/'COMPLETE.json')
    dist.barrier(group=group)
    if local==0:shutil.rmtree(local_dir)
