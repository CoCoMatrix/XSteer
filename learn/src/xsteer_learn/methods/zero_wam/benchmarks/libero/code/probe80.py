"""Restore three times; compare masks exactly and the genuine one-step updates numerically."""
import json
import math
import os
from pathlib import Path
import random
import shutil
import torch
import torch.distributed as dist
from compare_step import parameters,digest
from pair_parallel import paired_batches
from topology import placement
from update_gate import local,capture_parent,layout,stream_update,numeric,PROTOCOL,KEYS,LOSS_RTOL,LOSS_ATOL,UPDATE_RTOL

def put(path,value):
    tmp=path.with_suffix('.new')
    tmp.write_text(json.dumps(value,allow_nan=False))
    os.replace(tmp,path)

def probe(trainer,dataset,epoch,rank,world,group,mode,mask_stats):
    work=Path(os.environ['W'])
    root=Path(os.environ['ATTEMPT'])/'receipts'
    strategy=os.environ['PAIR_STRATEGY']
    folder=root/strategy
    folder.mkdir(exist_ok=True)
    stem=work/f'gate-v3-{strategy}-rank-{rank:02d}'
    state=stem.with_suffix('.json')
    location=stem.with_suffix('.location.json')
    identity=dict(step=trainer.step+1,parent=parameters(trainer),layout=layout(trainer.transformer))
    names={p:n for n,p in trainer.transformer.named_parameters()}
    identity['initial_adam']=digest({names[p]:s for p,s in trainer.optimizer.state.items()})
    valid,passes,stream=next(paired_batches(dataset,epoch,rank,world,skip_batches=trainer.step-epoch*((len(dataset)+39)//40)))
    micro,batch,weight=list(stream)[0]
    slot,replicas,lane=placement(rank,world)
    assert (passes,micro)==(1,0) and weight==(world/(replicas*valid) if slot<valid else 0.)
    trainer.gradient_accumulation_steps=1
    identity['input']=digest(batch)
    prepare=trainer._prepare_input_dict
    def capture(batch):
        inputs=prepare(batch)
        identity['model_input']=digest(inputs)
        return inputs
    trainer._prepare_input_dict=capture
    if mode=='unsplit':
        part_bytes=sum(local(p).numel()*local(p).element_size() for p in trainer.transformer.parameters())
        size=torch.tensor(part_bytes,dtype=torch.int64)
        dist.all_reduce(size,op=dist.ReduceOp.MAX,group=group)
        required=size.item()*int(os.environ['LOCAL_WORLD_SIZE'])+(1<<30)
        roots=[p for p in (work,Path('/dev/shm')) if p.is_dir() and shutil.disk_usage(p).free>=required]
        if not roots:raise RuntimeError('node scratch and shared memory lack space for one comparison image per shard')
        blob=roots[0]/f'{work.name}-mask-v3-rank{rank:02d}.bin'
        put(location,dict(file=str(blob),required_per_node=required))
    else:
        blob=Path(json.loads(location.read_bytes())['file'])
    before=None if mode=='optimized' else capture_parent(trainer.transformer)
    identity['pre_rng']=digest((random.getstate(),torch.get_rng_state(),torch.cuda.get_rng_state()))
    outcome=trainer._train_step(batch,micro)
    if outcome['optimizer_step_skipped']:raise ValueError('skipped comparison update')
    values=[float(outcome[k].detach().float().item()) for k in KEYS]
    if not all(math.isfinite(v) for v in values):raise ValueError('nonfinite comparison step')
    identity['scheduler']=digest(trainer.lr_scheduler.state_dict())
    identity['post_rng']=digest((random.getstate(),torch.get_rng_state(),torch.cuda.get_rng_state()))
    prior=None if mode=='unsplit' else json.loads(state.read_bytes())
    if prior and prior['stage']!={'reference':'unsplit','optimized':'reference'}[mode]:
        raise RuntimeError('incorrect rehearsal order')
    if prior and identity['layout']!=prior['identity']['layout']:raise RuntimeError('shard layout changed')
    metric=stream_update(trainer.transformer,before,blob,mode)
    del before
    if not all(math.isfinite(metric[k]) for k in ('norm_sq','error_sq')):raise ValueError('nonfinite weight update')
    if mode=='unsplit':
        put(state,dict(stage=mode,identity=identity,losses=values,**metric))
        dist.barrier(group=group)
        return
    row=dict(rank=rank,identity_diff=[k for k in identity if identity[k]!=prior['identity'].get(k)],
             model_input=identity['model_input'],losses=values,prior_losses=prior['losses'],prior_norm_sq=prior['norm_sq'],
             error_sq=metric['error_sq'],numel=metric['numel'],masks=mask_stats)
    rows=[None]*world
    dist.all_gather_object(rows,row,group=group)
    pair_equal=all(rows[i]['model_input']==rows[i+1]['model_input'] for i in range(0,2*(world-40),2))
    exact=all(not r['identity_diff'] for r in rows) and pair_equal and [r['rank'] for r in rows]==list(range(world))
    numbers=numeric(rows)
    masks_ok=None
    if mode=='optimized':
        masks_ok=all(set(r['masks'])=={'self_mask','cross_mask'} and all(
            s['checks']>0 and s['hits']>0 and s['misses']>0 and s['bits_checked']>0 and s['mismatches']==0
            for s in r['masks'].values()) for r in rows)
    passed=exact and numbers['passed'] and masks_ok is not False
    paired_path=folder/'unsplit-vs-paired.json'
    paired=json.loads(paired_path.read_bytes()) if mode=='optimized' else None
    if paired:
        passed=passed and paired['passed'] and paired['checkpoint_step']==trainer.step and paired['protocol']==PROTOCOL
    receipt=dict(protocol=PROTOCOL,strategy=strategy,passed=passed,world=world,checkpoint_step=trainer.step,probe_step=trainer.step+1,
                 comparison='cached_paired_vs_fresh_paired' if paired else 'fresh_paired_vs_unsplit',
                 physical_pair_input_equal=pair_equal,exact_identity=exact,mask_bitwise_equal=masks_ok,
                 numerical=numbers,thresholds=dict(loss_rtol=LOSS_RTOL,loss_atol=LOSS_ATOL,update_relative_l2=UPDATE_RTOL),
                 paired_baseline_passed=paired['passed'] if paired else None,ranks=rows)
    if rank==0:put(folder/'model-parity.json' if paired else paired_path,receipt)
    dist.barrier(group=group)
    if not passed and strategy=='head_only' and exact and masks_ok is not False and not numbers['passed']:
        blob.unlink()
        return
    if not passed:raise RuntimeError('Numerical or mask verification failed; see per-rank receipt')
    if mode=='reference':
        put(state,dict(stage=mode,identity=identity,losses=values,**metric))
    else:
        blob.unlink()
        if rank==0:put(root/'model-parity.json',receipt)
    dist.barrier(group=group)
