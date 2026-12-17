"""Train Zero-WAM on the complete RoboCasa365 pretraining release with visual prompts."""
import oss_retry  # noqa: F401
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

from wan_va import train as owner
from wan_va.configs import VA_CONFIGS
from data_path import RoboCasaWindows, read


def progress(phase):
    rank=int(os.environ["RANK"])
    p=Path(os.environ["ATTEMPT"])/"progress"/f"rank-{rank:02d}.json"
    save_json(p,{"rank":rank,"phase":phase,"host":socket.gethostname(),
                 "utc":datetime.datetime.now(datetime.timezone.utc).isoformat()},required=False)


def retry(fn, tries=8):
    import time
    for i in range(tries):
        try:return fn()
        except OSError as e:
            if i==tries-1:raise
            print("OSS_RETRY",i,repr(e),flush=True);time.sleep(2*(i+1))


def save_json(path, data, required=True):
    text=json.dumps(data,indent=2,allow_nan=False)+"\n"
    try:retry(lambda:path.write_text(text))
    except OSError:
        if required:raise
        print("OSS_SKIP",path,flush=True)


def train(config, run, work, rank, local, node, cpu_group):
    owner.MultiICLLeRobotLatentDataset = RoboCasaWindows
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
    world = dist.get_world_size()
    n = len(dataset)
    progress_dir = run/"metrics"
    total = math.ceil(n/world)*5
    assert len(loader)==38502 and total==192510 and n==924044
    if rank==0:
        save_json(run/"training_input_verified.json",dict(tasks=300,episodes=len(dataset.rows),windows=n,
            steps=total,epochs=5,world=world,prompt_equality_before_dropout=True,
            target_text_dropout=config.droptext_target,drop_icl=config.drop_icl))
    dist.barrier(group=cpu_group)
    original_loss = trainer.compute_loss
    weight = 1.
    def weighted(*args, **kwargs):
        if trainer.step == 0:progress("computing_first_loss")
        video,action,mcp=original_loss(*args,**kwargs)
        return video*weight,action*weight,[v*weight for v in mcp]
    trainer.compute_loss = weighted
    committed = 0
    for epoch in range(5):
        loader.sampler.set_epoch(epoch)
        for i,batch in enumerate(loader):
            valid = min(world,n-i*world)
            # DistributedSampler pads the final group. Remove the repeated examples'
            # gradient and rescale reduced means so each unique window counts once.
            weight = (world/valid if rank < valid else 0.)
            used_lr = trainer.optimizer.param_groups[0]["lr"]
            if trainer.step < 4:
                parameter = trainer.transformer.action_proj_out.weight.detach().to_local().flatten()[:65536]
                before = parameter.float().clone()
            if trainer.step == 0: progress("first_forward")
            result = trainer._train_step(batch,0)
            if trainer.step == 0: progress("first_update_returned")
            values = torch.stack([result[k].float().detach() for k in ("latent_loss","action_loss","mcp_loss")])
            dist.all_reduce(values)
            values /= world
            grad = float(result["total_norm"].item())
            skip = bool(result["optimizer_step_skipped"])
            if not torch.isfinite(values).all() or not math.isfinite(grad):
                raise RuntimeError(f"nonfinite gradient or loss at step {trainer.step+1}")
            delta = None
            if trainer.step < 4:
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
                     "train/epoch":epoch+(i+1)/len(loader),"train/real_windows":valid}
                if delta is not None:row["train/sample_max_parameter_change"]=delta
                save_json(progress_dir/f"{trainer.step:06d}.json",{"step":trainer.step,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),**row},required=False)
                if trainer.step<=4 or trainer.step%20==0:print("TRAIN",trainer.step,row,flush=True)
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
        retry(lambda:torch.save(rng, directory/f"rank-{rank:02d}-rng.pt"))
        dist.barrier(group=cpu_group)
        if local==0:
            for artifact in local_dir.iterdir():
                dst=directory/artifact.name
                def put():
                    shutil.copyfile(artifact,dst)
                    if dst.stat().st_size!=artifact.stat().st_size:raise OSError("size mismatch "+str(dst))
                retry(put)
        dist.barrier(group=cpu_group)
        if rank==0:
            metadata=dcp.FileSystemReader(directory).read_metadata()
            files={info.relative_path for info in metadata.storage_data.values()}
            assert files and all((directory/f).stat().st_size>0 for f in files)
            assert all((directory/f"rank-{r:02d}-rng.pt").stat().st_size>0 for r in range(world))
            save_json(directory/"COMPLETE.json",{"step":trainer.step,"epoch":epoch+1,"world":world,"shards":len(files)})
        dist.barrier(group=cpu_group)
        if local==0:shutil.rmtree(local_dir)
    trainer.save_checkpoint()
    if rank==0:
        export=trainer.save_dir/f"checkpoint_step_{trainer.step}"/"transformer"
        assert (export/"config.json").is_file() and any(export.glob("*.safetensors")) and trainer.step==total
        save_json(run/"RUN_COMPLETE.json",{"epochs":5,"steps":trainer.step,"committed":committed,"world":world,
                                          "inference_export":str(export),"run_id":os.environ["WANDB_RUN_ID"]})
    dist.barrier(group=cpu_group)


def main():
    import sys
    rank, local, node = [int(os.environ[k]) for k in ("RANK","LOCAL_RANK","NODE_RANK")]
    run, work, model = [Path(os.environ[k]) for k in ("RUN","W","MODEL")]
    if (work/"model").exists():model=work/"model"
    assert int(os.environ["WORLD_SIZE"])==24 and torch.cuda.device_count()==8
    torch.cuda.set_device(local)
    torch.set_num_threads(2)
    name=torch.cuda.get_device_name(local)
    assert "PPU" in name, name
    dist.init_process_group("cpu:gloo,cuda:nccl",timeout=datetime.timedelta(minutes=70))
    cpu = dist.new_group(backend="gloo",timeout=datetime.timedelta(minutes=70))
    identity=(socket.gethostname(),node,local,rank,name)
    devices=[None]*24
    dist.all_gather_object(devices,identity,group=cpu)
    assert len({x[0] for x in devices})==3 and len({(x[0],x[2]) for x in devices})==24
    ticket=torch.tensor(rank+1,device=local)
    dist.all_reduce(ticket)
    assert ticket.item()==300
    if rank==0:save_json(Path(os.environ["ATTEMPT"])/"topology.json",{"devices":devices,"collective":300})
    progress("collective_ready")
    torch.manual_seed(42)
    random.seed(42)
    cfg=deepcopy(VA_CONFIGS["robotwin_train"])
    cfg.rank,cfg.local_rank,cfg.world_size=rank,local,24
    cfg.model_path=str(model)
    cfg.save_root=str(run)
    cfg.empty_emb_path=str(work/"repo/wan_va/assets/empty_text_emb.pt")
    cfg.enable_wandb=False
    cfg.enable_dataset_index_cache=False
    cfg.load_worker=0
    cfg.dataset_path=str(work/"manifest/actions")
    cfg.action_stats_path=str(work/"manifest/actions/meta/action_stats.json")
    cfg.frame_chunk_size=1
    cfg.attn_window=16
    cfg.drop_icl=0.
    cfg.droptext_target=0.4
    cfg.action_per_frame=4
    cfg.learning_rate=1e-5
    cfg.warmup_steps=100
    cfg.num_steps=192510
    cfg.batch_size=1
    cfg.gradient_accumulation_steps=1
    cfg.dataset_sources=[dict(name="robocasa365",weight=1.,config=deepcopy(cfg))]
    train(cfg,run,work,rank,local,node,cpu)
    dist.destroy_process_group()


if __name__=="__main__":
    main()
