"""Train Zero-WAM on the all 50 paired RoboTwin tasks with visual prompts."""
import datetime
import json
import math
import os
import random
import shutil
import socket
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict
from copy import deepcopy
from pair_parallel import paired_batches as epoch_batches, install_pair
from resume_state import restore
from topology import placement
from handoff_state import save_generation, resume_prefix, requested, prove_coverage

from wan_va import train as owner
from wan_va.configs import VA_CONFIGS
from wan_va.configs.va_robotwin_cfg import load_robotwin_norm_stat
from robot_source import read
from windows import LiberoDataset, RobotDataset, HISTORY
BENCH=os.environ['BENCH']
EPOCHS={'libero-plus':10,'robotwin':5}[BENCH]


def progress(phase):
    rank=int(os.environ["RANK"])
    p=Path(os.environ["ATTEMPT"])/"progress"/f"rank-{rank:02d}.json"
    save_json(p,{"rank":rank,"phase":phase,"host":socket.gethostname(),
                 "utc":datetime.datetime.now(datetime.timezone.utc).isoformat()})


def save_json(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def train(config, run, work, rank, local, node, cpu_group):
    # Keep the exact per-rank sample and global mean; gather weights within each 16-device node.
    from torch.distributed.device_mesh import init_device_mesh
    from wan_va.distributed import fsdp as fsdp_owner
    mesh = init_device_mesh("cuda", (int(os.environ["PODS"]), int(os.environ["LOCAL_WORLD_SIZE"])), mesh_dim_names=("replicate", "shard"))
    expected = (node, local)
    if tuple(mesh.get_coordinate()) != expected:
        raise RuntimeError(f"Unexpected communication layout for {rank}: {mesh.get_coordinate()}")
    wrap = fsdp_owner.fully_shard
    def hybrid_shard(module, **kwargs):
        return wrap(module, mesh=mesh, **kwargs)
    fsdp_owner.fully_shard = hybrid_shard
    from ppu_attention import install
    from wan_va.modules import icl_model
    install(icl_model)
    assert BENCH == "libero-plus"
    mode = os.environ["LIBERO_CACHE_MODE"]
    if mode not in ("unsplit", "reference", "optimized", "train"):
        raise ValueError(mode)
    mask_stats = None
    if mode in ("optimized","train"):
        if mode == "optimized":
            from mask_gate import install_checked
            mask_stats = install_checked(icl_model)
        else:
            from cached_visibility import install_cached
            mask_stats = install_cached(icl_model)
    logical, replicas, lane = placement(rank, dist.get_world_size())
    strategy=os.environ['PAIR_STRATEGY']
    assert strategy in ('head_only', 'full')
    if mode != "unsplit" and replicas == 2 and strategy=='head_only':
        peer = rank//2*2
        pair = dist.new_group([peer,peer+1], backend="nccl", use_local_synchronization=True)
        install_pair(icl_model,pair,split_tokens=False)
    owner.MultiICLLeRobotLatentDataset = LiberoDataset if BENCH=='libero-plus' else RobotDataset
    configure=owner._configure_model
    def configure_observed(*args,**kwargs):
        progress("sharding")
        model=configure(*args,**kwargs)
        progress("optimizer_and_loader")
        return model
    owner._configure_model=configure_observed
    progress("loading_weights")
    trainer = owner.Trainer(config)
    progress("trainer_ready")
    trainer.transformer.train()
    torch.manual_seed(1311+rank)
    random.seed(1311+rank)
    loader = trainer.train_loader
    dataset = loader.dataset
    if mode in ("optimized","train"):
        dataset.cache = work / "episode_latents"
        dataset.payload.cache_clear()
    world = dist.get_world_size()
    n = len(dataset)
    progress_dir = run/"metrics"
    assert world == 48
    steps_per_epoch=math.ceil(n/40)
    total=EPOCHS*steps_per_epoch
    assert 10000 <= total <= 20000 and total==config.num_steps, total
    names=sorted(dataset.tasks)
    representatives={}
    for idx,(ep,start,end) in enumerate(dataset.windows):
        if start==0:
            representatives.setdefault(dataset.rows[ep]['task'],idx)
    assert set(names)==set(representatives)
    seen=[]
    for name in names[rank::world]:
        sample=dataset.before_dropout(representatives[name])
        t=sample['text_emb']
        assert torch.equal(t,sample['icl_text_emb']) and torch.isfinite(t).all()
        assert not torch.equal(t,dataset.empty_emb) and sample['actions_mask'].any()
        assert sample['actions'].shape[1]==sample['latents'].shape[1]
        seen.append(name)
    groups=[None]*world
    dist.all_gather_object(groups,seen,group=cpu_group)
    assert sorted(k for group in groups for k in group)==names
    if rank==0:
        sizes=[b-a for _,a,b in dataset.windows]
        assert max(sizes)==HISTORY and {e for e,_,_ in dataset.windows}==set(range(len(dataset.rows)))
        save_json(Path(os.environ['ATTEMPT'])/'training_input_verified.json',dict(tasks=len(names),episodes=len(dataset.rows),
            windows=n,world=world,global_batch=40,paired_slots=world-40,single_slots=80-world,epochs=EPOCHS,steps=total,steps_per_epoch=steps_per_epoch,
            sample_frames_min=min(sizes),sample_frames_max=max(sizes),samples_longer_than_16=sum(v>16 for v in sizes),
            learning_rate=config.learning_rate,warmup=config.warmup_steps,action_per_frame=config.action_per_frame,
            attn_window=config.attn_window,latent_stride=1,pre_dropout_elementwise_equal=True,
            target_text_dropout=config.droptext_target,drop_icl=config.drop_icl))
    dist.barrier(group=cpu_group)
    # Finish local input preparation on every node before any rank enters FSDP's first forward.
    prepare = trainer._prepare_input_dict
    def prepare_checked(batch):
        if trainer.step != 0:
            return prepare(batch)
        progress("preparing_first_input")
        prepared = prepare(batch)
        torch.cuda.synchronize(local)
        progress("first_input_ready")
        dist.monitored_barrier(group=cpu_group, timeout=datetime.timedelta(minutes=5), wait_all_ranks=True)
        progress("entering_sharded_forward")
        return prepared
    trainer._prepare_input_dict = prepare_checked
    original_loss = trainer.compute_loss
    weight = 1.
    def weighted(*args, **kwargs):
        if trainer.step == 0:progress("computing_first_loss")
        video,action,mcp=original_loss(*args,**kwargs)
        return video*weight,action*weight,[v*weight for v in mcp]
    trainer.compute_loss = weighted
    first_epoch, committed = restore(trainer,rank,cpu_group,world,steps_per_epoch)
    cursor = trainer.step - first_epoch * steps_per_epoch
    from itertools import islice
    from length_batches import global_batches
    first_block=next(islice(global_batches([b-a for _,a,b in dataset.windows],first_epoch,40),cursor,None))
    weight=world/(len(first_block)*replicas) if logical < len(first_block) else 0.0
    if mode != "train":
        from probe80 import probe
        probe(trainer, dataset, first_epoch, rank, world, cpu_group, mode, mask_stats)
        return
    receipt = read(Path(os.environ["ATTEMPT"])/"receipts/model-parity.json")
    if not (receipt["strategy"] == strategy and receipt["protocol"] == "exact-mask-numeric-update-v3" and receipt["mask_bitwise_equal"]
            and receipt["numerical"]["passed"] and receipt["paired_baseline_passed"]
            and receipt["passed"] and receipt["world"] == world
            and receipt["checkpoint_step"] == trainer.step):
        raise RuntimeError("Missing matching full-model update comparison")
    resume_step = trainer.step
    attempt = Path(os.environ["ATTEMPT"])
    replay_through = 0
    replay_metrics = attempt/"replayed-metrics"
    if rank == 0:
        replay_metrics.mkdir(exist_ok=True)
    dist.barrier(group=cpu_group)
    if rank == 0:
        save_json(Path(os.environ["ATTEMPT"])/"restored.json",
                  dict(epoch=first_epoch,step=resume_step,committed=committed,world=world))
    for epoch in range(first_epoch,EPOCHS):
        offset=cursor if epoch==first_epoch else 0
        dataset.consumed_indices=resume_prefix(dataset,epoch,offset,rank,world)
        if offset:
            proof=prove_coverage(dataset,epoch,offset,rank,world,cpu_group)
            source=read(Path(os.environ["ATTEMPT"])/"release.json")
            assert proof == read(Path(source["checkpoint"])/"coverage.json")
        batches=epoch_batches(dataset,epoch,rank,world,batch_size=40,skip_batches=offset)
        for i,(valid,passes,stream) in enumerate(batches,start=offset):
            trainer.gradient_accumulation_steps=passes
            used_lr = trainer.optimizer.param_groups[0]["lr"]
            if trainer.step < resume_step + 3:
                parameter = trainer.transformer.action_proj_out.weight.detach().to_local().flatten()[:65536]
                before = parameter.float().clone()
            if trainer.step == 0: progress("first_forward")
            values=torch.zeros(3,device=local,dtype=torch.float32)
            for micro,batch,weight in stream:
                result=trainer._train_step(batch,micro)
                values+=torch.stack([result[k].float().detach() for k in ("latent_loss","action_loss","mcp_loss")])
            if trainer.step == 0: progress("first_update_returned")
            dist.all_reduce(values)
            values /= world
            grad = float(result["total_norm"].item())
            skip = bool(result["optimizer_step_skipped"])
            if not torch.isfinite(values).all() or not math.isfinite(grad):
                raise RuntimeError(f"nonfinite gradient or loss at step {trainer.step+1}")
            delta = None
            if trainer.step < resume_step + 3:
                current = trainer.transformer.action_proj_out.weight.detach().to_local().flatten()[:65536]
                change = (current.float() - before).abs().max() if before.numel() else before.new_zeros(())
                dist.all_reduce(change,op=dist.ReduceOp.MAX)
                delta=float(change.item())
            trainer.step += 1
            committed += int(not skip)
            if rank == 0:
                video,action,mcp=values.tolist()
                row={"train/loss":video+action+mcp,"train/action_loss":action,"train/video_loss":video,
                     "train/mcp_loss":mcp,"train/grad_norm":grad,"train/lr":used_lr,
                     "train/skipped_update":int(skip),"train/committed":committed,
                     "train/epoch":epoch+(i+1)/steps_per_epoch,"train/real_windows":valid}
                if delta is not None:row["train/sample_max_parameter_change"]=delta
                metric_dir = progress_dir
                if trainer.step <= replay_through:
                    prior = read(progress_dir/f"{trainer.step:06d}.json")
                    if any(prior[key] != row[key] for key in ("train/epoch","train/real_windows","train/lr")):
                        raise RuntimeError(f"Replay schedule changed at {trainer.step}")
                    metric_dir = replay_metrics
                if (metric_dir/f"{trainer.step:06d}.json").exists():
                    raise RuntimeError(f"Would overwrite existing training step {trainer.step}")
                save_json(metric_dir/f"{trainer.step:06d}.json",{"step":trainer.step,**row})
                if trainer.step <=4 or trainer.step%20==0:print("TRAIN",trainer.step,row,flush=True)
            if trainer.step in (5770, 6179):
                subset=prove_coverage(dataset,epoch,i+1,rank,world,cpu_group)
                directory=run/"handoffs"/f"{attempt.name}-step-{trainer.step:06d}"
                save_generation(trainer,run,work,directory,rank,local,world,cpu_group,epoch,i+1,committed,subset)
            if world==56 and i+1 < steps_per_epoch and requested(rank,cpu_group):
                subset=prove_coverage(dataset,epoch,i+1,rank,world,cpu_group)
                directory=run/"handoffs"/f"step-{trainer.step:06d}"
                save_generation(trainer,run,work,directory,rank,local,world,cpu_group,epoch,i+1,committed,subset)
                if rank==0: save_json(Path(os.environ["ATTEMPT"])/"handoff-complete.json",dict(checkpoint=str(directory),epoch=epoch,step=trainer.step,cursor=i+1,world=world,committed=committed))
                dist.barrier(group=cpu_group)
                return
        lanes=[None]*world
        dist.all_gather_object(lanes,dataset.consumed_indices,group=cpu_group)
        actual=sorted(idx for lane in lanes for idx in lane)
        if actual!=list(range(n)):
            raise RuntimeError("Per-rank consumed windows do not match the full manifest")
        if rank==0:
            save_json(Path(os.environ["ATTEMPT"])/"receipts"/f"coverage-epoch-{epoch+1:02d}.json",
                      dict(epoch=epoch+1,unique_windows=n,effective_exposures=len(actual),updates=i+1,
                           committed=committed,global_step=trainer.step))
        generation = f"epoch-{epoch+1:02d}-step-{trainer.step:06d}"
        directory = run/"checkpoints"/generation
        local_dir=work/generation
        local_dir.mkdir(exist_ok=True)
        model_sd,opt_sd=get_state_dict(trainer.transformer,trainer.optimizer)
        dcp.save({"model":model_sd,"optimizer":opt_sd},checkpoint_id=local_dir,process_group=cpu_group)
        del model_sd,opt_sd
        directory.mkdir(parents=True,exist_ok=True)
        rng=dict(cpu=torch.get_rng_state(),ppu=torch.cuda.get_rng_state(local),python=random.getstate(),
                 lr_scheduler=trainer.lr_scheduler.state_dict(),step=trainer.step,committed=committed,epoch=epoch+1)
        torch.save(rng, directory/f"rank-{rank:02d}-rng.pt")
        dist.barrier(group=cpu_group)
        if local==0:
            for artifact in local_dir.iterdir():
                dst=directory/artifact.name
                shutil.copyfile(artifact,dst)
                assert dst.stat().st_size==artifact.stat().st_size
        dist.barrier(group=cpu_group)
        if rank==0:
            metadata=dcp.FileSystemReader(directory).read_metadata()
            files={info.relative_path for info in metadata.storage_data.values()}
            assert files and all((directory/f).stat().st_size>0 for f in files)
            assert all((directory/f"rank-{r:02d}-rng.pt").stat().st_size>0 for r in range(world))
            save_json(directory/"COMPLETE.json",{"step":trainer.step,"epoch":epoch+1,"world":world,"shards":len(files)})
        dist.barrier(group=cpu_group)
        if rank==0: shutil.copyfile(run/'inference_contract.json',directory/'inference_contract.json')
        if local==0:shutil.rmtree(local_dir)
        dist.barrier(group=cpu_group)
        if world==56 and epoch+1 < 5 and requested(rank,cpu_group):
            if rank==0: save_json(Path(os.environ['ATTEMPT'])/'handoff-complete.json',dict(checkpoint=str(directory),epoch=epoch+1,step=trainer.step,cursor=0,world=world,committed=committed))
            dist.barrier(group=cpu_group)
            return
    trainer.save_checkpoint()
    if rank==0:
        export=trainer.save_dir/f"checkpoint_step_{trainer.step}"/"transformer"
        assert (export/"config.json").is_file() and any(export.glob("*.safetensors")) and trainer.step==total
        save_json(run/"RUN_COMPLETE.json",{"epochs":EPOCHS,"steps":trainer.step,"committed":committed,"world":world,
                                          "inference_export":str(export),"run_id":os.environ["WANDB_RUN_ID"]})
    dist.barrier(group=cpu_group)


def main():
    import sys
    rank, local, node = [int(os.environ[k]) for k in ("RANK","LOCAL_RANK","NODE_RANK")]
    run, work, model = [Path(os.environ[k]) for k in ("RUN","W","MODEL")]
    if (work/"model").exists():model=work/"model"
    pods,slots=[int(os.environ[k]) for k in ("PODS","LOCAL_WORLD_SIZE")]
    world=pods*slots
    assert int(os.environ["WORLD_SIZE"])==world and torch.cuda.device_count()==slots
    torch.cuda.set_device(local)
    torch.set_num_threads(2)
    name=torch.cuda.get_device_name(local)
    assert "PPU" in name, name
    dist.init_process_group("cpu:gloo,cuda:nccl",timeout=datetime.timedelta(minutes=12))
    cpu = dist.new_group(backend="gloo",timeout=datetime.timedelta(minutes=70))
    identity=(socket.gethostname(),node,local,rank,name)
    devices=[None]*world
    dist.all_gather_object(devices,identity,group=cpu)
    assert len({x[0] for x in devices})==pods and len({(x[0],x[2]) for x in devices})==world
    ticket=torch.tensor(rank+1,device=local)
    dist.all_reduce(ticket)
    assert ticket.item()==world*(world+1)//2
    if rank==0:save_json(Path(os.environ["ATTEMPT"])/"topology.json",{"devices":devices,"collective":world*(world+1)//2})
    # Exercise the same payload and rank ordering that timed out on the former allocation.
    progress("checking_full_size_all_gather")
    part = torch.full((1413584,), rank, device=local, dtype=torch.bfloat16)
    combined = torch.empty(world * part.numel(), device=local, dtype=part.dtype)
    dist.all_gather_into_tensor(combined, part)
    by_rank = combined.view(world, -1)
    expected = torch.arange(world, device=local, dtype=part.dtype)
    assert torch.equal(by_rank.amin(dim=1), expected) and torch.equal(by_rank.amax(dim=1), expected)
    del part, combined, by_rank, expected
    dist.monitored_barrier(group=cpu, timeout=datetime.timedelta(minutes=5), wait_all_ranks=True)
    if rank == 0:
        save_json(Path(os.environ["ATTEMPT"]) / "communication_verified.json", {"ranks":world, "elements_per_rank":1413584, "all_values_verified":True})
    progress("collective_ready")

    torch.manual_seed(42)
    random.seed(42)
    cfg=deepcopy(VA_CONFIGS["robotwin_train"])
    cfg.rank,cfg.local_rank,cfg.world_size=rank,local,world
    cfg.model_path=str(model)
    cfg.save_root=str(run)
    cfg.empty_emb_path=str(work/"repo/wan_va/assets/empty_text_emb.pt")
    cfg.enable_wandb=False
    cfg.enable_dataset_index_cache=False
    cfg.load_worker=0
    cfg.excluded_task_names=[]
    cfg.expected_num_train_tasks=50
    cfg.dataset_path=os.environ.get('ROBOT_DATA', "")
    cfg.action_stats_path=os.environ.get('ACTION_STATS', "")
    if BENCH=='robotwin':
        cfg.norm_stat=load_robotwin_norm_stat(cfg.action_stats_path)
    else:
        cfg.action_per_frame=4
        cfg.drop_icl=0.
        cfg.expected_num_train_tasks=40
        cfg.dataset_path=str(work/'manifest')
    cfg.gradient_accumulation_steps=1
    cfg.learning_rate=1e-4
    cfg.warmup_steps=200
    cfg.frame_chunk_size=1
    cfg.attn_window=HISTORY
    cfg.num_steps=int(read(run/'plan.json')['total_steps'])
    cfg.dataset_sources=[dict(name=BENCH,weight=1.,config=deepcopy(cfg))]
    train(cfg,run,work,rank,local,node,cpu)
    dist.destroy_process_group()


if __name__=="__main__":
    main()
