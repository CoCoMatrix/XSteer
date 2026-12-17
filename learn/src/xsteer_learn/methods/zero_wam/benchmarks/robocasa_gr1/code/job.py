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
from cached_visibility import install_cached
from visibility import attach

from wan_va import train as owner
from wan_va.configs import VA_CONFIGS
from dataset import GR1Dataset, HISTORY, read
BENCH="robocasa_gr1"
EPOCHS=2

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
    install_cached(icl_model)
    if rank == 0:
        attach(icl_model,run)
    peer = rank // 2 * 2
    pair = dist.new_group([peer,peer+1],backend="nccl",use_local_synchronization=True)
    install_pair(icl_model,pair,split_tokens=False)
    owner.MultiICLLeRobotLatentDataset = GR1Dataset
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
    torch.manual_seed(1311+rank//2)
    random.seed(1311+rank//2)
    loader = trainer.train_loader
    dataset = loader.dataset
    world = dist.get_world_size()
    n = len(dataset)
    progress_dir = run/"metrics"
    assert world == 80
    steps_per_epoch=math.ceil(n/40)
    total=EPOCHS*steps_per_epoch
    plan=read(run/'plan.json')
    assert total==config.num_steps==plan['total_steps'] and n==plan['windows'], (total,n)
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
            windows=n,world=world,global_batch=40,parallel_peers=2,epochs=EPOCHS,steps=total,steps_per_epoch=steps_per_epoch,
            sample_frames_min=min(sizes),sample_frames_max=max(sizes),samples_longer_than_16=sum(v>16 for v in sizes),
            learning_rate=config.learning_rate,warmup=config.warmup_steps,action_per_frame=config.action_per_frame,
            attn_window=config.attn_window,frame_chunk_size=config.frame_chunk_size,latent_stride=1,pre_dropout_elementwise_equal=True,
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
    first_epoch=committed=resume_step=0
    assert trainer.step==0
    if rank==0:
        save_json(run/'receipts'/'optimizer.json',dict(total_params=sum(p.numel() for p in trainer.transformer.parameters()),
            trainable_params=sum(p.numel() for p in trainer.transformer.parameters() if p.requires_grad),
            optimizer=type(trainer.optimizer).__name__,defaults={k:str(v) for k,v in trainer.optimizer.defaults.items()},
            lr=config.learning_rate,warmup=config.warmup_steps))
    for epoch in range(first_epoch,EPOCHS):
        dataset.consumed_indices=[]
        for i,(valid,passes,stream) in enumerate(epoch_batches(dataset,epoch,rank,world,batch_size=40)):
            trainer.gradient_accumulation_steps=passes
            used_lr = trainer.optimizer.param_groups[0]["lr"]
            if trainer.step < 8:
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
            if trainer.step < 8:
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
                if (progress_dir/f"{trainer.step:06d}.json").exists():
                    raise RuntimeError(f"Would overwrite existing training step {trainer.step}")
                save_json(progress_dir/f"{trainer.step:06d}.json",{"step":trainer.step,**row})
                if trainer.step <=4 or trainer.step%20==0:print("TRAIN",trainer.step,row,flush=True)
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
        rngfile=work/f"rank-{rank:02d}-rng.pt"
        torch.save(rng,rngfile)
        from io_checked import copy_checked
        copy_checked(rngfile,directory/rngfile.name,read_back=True)
        dist.barrier(group=cpu_group)
        if local==0:
            for artifact in local_dir.iterdir():
                dst=directory/artifact.name
                copy_checked(artifact,dst,read_back=True)
                assert dst.stat().st_size==artifact.stat().st_size
        dist.barrier(group=cpu_group)
        if rank==0:
            metadata=dcp.FileSystemReader(directory).read_metadata()
            files={info.relative_path for info in metadata.storage_data.values()}
            assert files and all((directory/f).stat().st_size>0 for f in files)
            assert all((directory/f"rank-{r:02d}-rng.pt").stat().st_size>0 for r in range(world))
            for artifact in ("action_stats.json","inference_contract.json","plan.json"):
                copy_checked(run/artifact,directory/artifact,read_back=True)
            save_json(directory/"COMPLETE.json",{"step":trainer.step,"epoch":epoch+1,"world":world,"shards":len(files)})
        dist.barrier(group=cpu_group)
        if local==0:shutil.rmtree(local_dir)
    trainer.save_checkpoint()
    dist.barrier(group=cpu_group)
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
    assert (pods,slots,world)==(5,16,80) and int(os.environ["WORLD_SIZE"])==world and torch.cuda.device_count()==slots
    torch.cuda.set_device(local)
    torch.set_num_threads(2)
    name=torch.cuda.get_device_name(local)
    assert "PPU" in name, name
    dist.init_process_group("cpu:gloo,cuda:nccl",timeout=datetime.timedelta(minutes=12))
    cpu = dist.new_group(backend="gloo",timeout=datetime.timedelta(minutes=70))
    identity=(socket.gethostname(),node,local,rank,name,os.getpid(),torch.__version__,str(dist.get_backend()),str(run))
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
    cfg.expected_num_train_tasks=read(run/'plan.json')['task_count']
    cfg.action_per_frame=4
    cfg.drop_icl=0.
    cfg.droptext_target=0.4
    cfg.batch_size=1
    cfg.dataset_path=str(work)
    cfg.load_robotwin_stats_from_dataset=False
    cfg.action_stats_path=str(work/'action_stats.json')
    cfg.norm_stat=read(work/'action_stats.json')
    from action_contract import SLOTS
    cfg.used_action_channel_ids=list(SLOTS)
    cfg.inverse_used_action_channel_ids=[SLOTS.index(i) if i in SLOTS else len(SLOTS) for i in range(30)]
    cfg.height=128
    cfg.width=128
    cfg.obs_cam_keys=['observation.images.ego_view']
    cfg.gradient_accumulation_steps=1
    cfg.learning_rate=1e-4
    cfg.warmup_steps=200
    cfg.frame_chunk_size=2
    cfg.attn_window=HISTORY
    cfg.num_steps=int(read(run/'plan.json')['total_steps'])
    cfg.dataset_sources=[dict(name=BENCH,weight=1.,config=deepcopy(cfg))]
    train(cfg,run,work,rank,local,node,cpu)
    dist.destroy_process_group()


if __name__=="__main__":
    main()
