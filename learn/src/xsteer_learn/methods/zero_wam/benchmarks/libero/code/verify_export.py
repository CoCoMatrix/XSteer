"""Read the full checkpoint series and load the final standalone policy on CPU."""
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from wan_va.modules.icl_model import WanICLTransformer3DModel


def read(path):
    return json.loads(path.read_bytes())

def verify_metrics(run, limit):
    committed = windows = 0
    def metric(step):
        return read(run / "metrics" / f"{step:06d}.json")
    with ThreadPoolExecutor(max_workers=8) as pool:
        for step, row in enumerate(pool.map(metric, range(1,limit+1)), 1):
            assert row["step"] == step and row["train/skipped_update"] in (0,1)
            assert all(math.isfinite(row[k]) for k in (
                "train/loss", "train/video_loss", "train/action_loss", "train/grad_norm"))
            committed += 1-row["train/skipped_update"]
            assert row["train/committed"] == committed
            tail = step % 1335 == 0
            assert row["train/real_windows"] == (21 if tail else 40)
            windows += row["train/real_windows"]
            if tail:
                assert windows == 53381*(step//1335)
    return committed,windows


def main():
    run, attempt = (Path(os.environ[k]) for k in ("RUN", "ATTEMPT"))
    result = read(run / "RUN_COMPLETE.json")
    restored = read(attempt / "restored.json")
    assert (result["epochs"], result["steps"], result["world"]) == (10, 13350, 80)
    previous_contract = (run / "inference_contract.json").read_bytes()
    verified = []
    for epoch in range(1, 11):
        step = epoch * 1335
        folder = run / "checkpoints" / f"epoch-{epoch:02}-step-{step:06}"
        marker = read(folder / "COMPLETE.json")
        assert (marker["epoch"], marker["step"]) == (epoch, step)
        assert (folder / "inference_contract.json").read_bytes() == previous_contract
        meta = dcp.FileSystemReader(folder).read_metadata()
        sizes = {}
        for item in meta.storage_data.values():
            sizes[item.relative_path] = max(sizes.get(item.relative_path, 0), item.offset + item.length)
        assert sizes and len(sizes) == marker["shards"]
        assert all((folder / name).stat().st_size >= size > 0 for name, size in sizes.items())
        assert all((folder / f"rank-{rank:02}-rng.pt").stat().st_size for rank in range(marker["world"]))
        if epoch > restored["epoch"]:
            coverage = read(attempt / "receipts" / f"coverage-epoch-{epoch:02}.json")
            assert (coverage["unique_windows"], coverage["effective_exposures"], coverage["updates"]) == (53381,53381,1335)
        verified.append(step)
    exported = Path(result["inference_export"])
    model, errors = WanICLTransformer3DModel.from_pretrained(
        str(exported), torch_dtype=torch.bfloat16, local_files_only=True, output_loading_info=True)
    assert not any(errors.values()), errors
    model.eval()
    parameters = 0
    for param in model.parameters():
        assert param.device.type == "cpu"
        for chunk in param.detach().reshape(-1).split(1 << 22):
            assert torch.isfinite(chunk).all().item()
        parameters += param.numel()
    assert parameters > 1_000_000_000
    committed,windows = verify_metrics(run,13350)
    assert (committed,windows) == (result["committed"],533810)
    receipt = dict(epoch_checkpoints=verified, model_parameters=parameters, all_weights_finite=True,
                   inference_export=str(exported), scheduled_updates=13350, committed=result["committed"],
                   skipped_updates=13350-committed, effective_windows=windows)
    (attempt / "receipts/final-verified.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
