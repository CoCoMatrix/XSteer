"""Convert g1-annotated RoboTwin demos into LingBot-VA training samples, one per subtask.

Each g1 stage [start, end) of an episode becomes one sample, like one `action_config`
segment of LingBot-VA's own data:

- video latents of the three cameras (Wan2.2 VAE, LingBot-VA's RoboTwin layout: head at
  256x320, wrists at 128x160, frames every 4 rows, 1 + 4k frames),
- the 16-d end-effector action rows of the stage (left pose 7 + gripper, right pose 7 +
  gripper; hdf5 `action/*`, which equals RoboTwin's `endpose` of the next row),
- the subtask text (g1 `L_rich`) as a umT5 embedding, shared across stages by text,
- "prefix" image latents that the model reads before the video: the g1 canvas drawn in one
  image (`overlay`, the annotation's overlay.jpg), the marks drawn one per image (`box`,
  `trace`, `point`, bench's g1 drawing on start.jpg), the plain start frame (`start`) and the
  goal image (`goal`). Training picks which of them to use (see train.py --prefix-keys).

Output layout (<out>):
    index.jsonl                one line per sample
    samples/<task>/<stage>.pt  latents, actions, prefix latents
    text/<sha1>.pt             text embeddings [512, 4096] bf16
    empty_emb.pt               embedding of "" (classifier-free guidance dropout)

Run with the lingbot env, shard across GPUs with --shard i/n, merge with `index`.

`lcoord` adds a second text per sample, the subtask's marks written as text coordinates
(bench xsteer.primitives.lcoord.lcoord_sentence on steer.json, the function S2's lcoord mode
calls): lcoord.jsonl {id, text, text_key}, embeddings in text/ like the L_rich ones.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

STRIDE = 4  # rows between sampled video frames (LingBot-VA RoboTwin: 16 actions per latent frame)
HEAD_HW = (256, 320)
WRIST_HW = (128, 160)
CAMS = {  # LingBot-VA key -> hdf5 camera
    "observation.images.cam_high": "cam_head",
    "observation.images.cam_left_wrist": "cam_left_wrist",
    "observation.images.cam_right_wrist": "cam_right_wrist",
}
PREFIX_KEYS = ("overlay", "box", "trace", "point", "start", "goal")
MIN_LATENT_FRAMES = 2


def load_bench_draw(bench_root):
    """bench's g1 drawing (numpy + PIL only), loaded by path so the env needs no bench install."""
    path = Path(bench_root) / "xsteer/primitives/draw.py"
    spec = importlib.util.spec_from_file_location("bench_g1_draw", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage_records(run):
    """All g1 stages of the run; a later run dir (run_retry*) overrides an earlier one."""
    stages = {}
    for run_dir in sorted(Path(run).glob("run*")):
        for manifest in sorted(run_dir.glob("*/manifest.json")):
            task_dir = manifest.parent
            located = {}  # one listing per part dir: globbing per stage is slow on bosfs
            for part in sorted((task_dir / "parts").iterdir()):
                for name in os.listdir(part):
                    located[name] = part / name / "steer"
            for stage in json.loads(manifest.read_text())["stages"]:
                if stage["id"] in located:
                    stages[stage["id"]] = dict(stage=stage, steer=str(located[stage["id"]]))
    return [stages[k] for k in sorted(stages)]


def frame_ids(start, end):
    ids = list(range(start, end, STRIDE))
    n = (len(ids) - 1) // 4 * 4 + 1
    return ids[:n] if n >= 1 + 4 * (MIN_LATENT_FRAMES - 1) else None


class Encoder:
    def __init__(self, model_root, device):
        from diffusers import AutoencoderKLWan
        from transformers import T5TokenizerFast, UMT5EncoderModel

        self.device = device
        self.vae = AutoencoderKLWan.from_pretrained(f"{model_root}/vae", torch_dtype=torch.bfloat16)
        self.vae.to(device).eval()
        self.mean = torch.tensor(self.vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        self.inv_std = 1.0 / torch.tensor(self.vae.config.latents_std, device=device).view(
            1, -1, 1, 1, 1
        )
        self.tokenizer = T5TokenizerFast.from_pretrained(f"{model_root}/tokenizer")
        self.text_encoder = UMT5EncoderModel.from_pretrained(
            f"{model_root}/text_encoder", torch_dtype=torch.bfloat16
        )
        self.text_encoder.to(device).eval()

    @torch.no_grad()
    def video(self, frames, hw):
        """T x H x W x 3 uint8 frames -> normalized latent [C, f, h, w] (server math)."""
        x = torch.from_numpy(np.ascontiguousarray(frames)).float().permute(3, 0, 1, 2)  # C T H W
        x = F.interpolate(x, size=hw, mode="bilinear", align_corners=False)
        x = (x / 255.0 * 2.0 - 1.0).unsqueeze(0).to(self.device, torch.bfloat16)
        mu = self.vae.encode(x).latent_dist.mean
        return ((mu.float() - self.mean) * self.inv_std)[0].to(torch.bfloat16).cpu()

    @torch.no_grad()
    def text(self, prompt, max_len=512):
        """umT5 embedding padded with zeros to max_len, as wan_va_server._get_t5_prompt_embeds."""
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean

        inputs = self.tokenizer(
            [prompt_clean(prompt)],
            padding="max_length",
            max_length=max_len,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        n = int(inputs.attention_mask.sum())
        emb = self.text_encoder(
            inputs.input_ids.to(self.device), inputs.attention_mask.to(self.device)
        ).last_hidden_state[0, :n]
        out = torch.zeros(max_len, emb.shape[-1], dtype=torch.bfloat16)
        out[:n] = emb.to(torch.bfloat16).cpu()
        return out


def decode_jpegs(blobs):
    return np.stack([np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGB")) for b in blobs])


def hdf5_path(raw_root, task, episode):
    return (
        Path(raw_root)
        / "new"
        / task
        / task
        / "aloha_agilex"
        / "data"
        / f"episode_{episode:07d}.hdf5"
    )


def prefix_images(steer_dir, draw):
    steer_dir = Path(steer_dir)
    report = json.loads((steer_dir / "steer.json").read_text())
    start = Image.open(steer_dir / "start.jpg").convert("RGB")
    images = {"overlay": Image.open(steer_dir / "overlay.jpg").convert("RGB"), "start": start}
    for kind in ("box", "trace", "point"):
        if report[kind].get("status") == "ok":
            images[kind] = draw.draw(start, report, (kind,), style="area", scale=1.0)
    goal = steer_dir / "goal.png"
    if goal.exists():
        images["goal"] = Image.open(goal).convert("RGB")
    status = {k: report[k].get("status") for k in ("box", "point", "trace", "contact")}
    return images, status


def text_key(text):
    return hashlib.sha1(text.encode()).hexdigest()


def convert(args):
    out = Path(args.output)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "text").mkdir(parents=True, exist_ok=True)
    draw = load_bench_draw(args.bench)
    records = stage_records(args.run)
    if args.tasks:
        records = [r for r in records if r["stage"]["task"] in set(args.tasks)]
    if args.limit:
        records = records[: args.limit]
    i, n = (int(x) for x in args.shard.split("/"))
    episodes = sorted({(r["stage"]["task"], int(r["stage"]["episode"])) for r in records})
    mine = set(episodes[i - 1 :: n])
    records = [r for r in records if (r["stage"]["task"], int(r["stage"]["episode"])) in mine]
    enc = Encoder(args.model, f"cuda:{args.device}" if args.device.isdigit() else args.device)
    if not (out / "empty_emb.pt").exists():
        torch.save(enc.text(""), out / "empty_emb.pt")

    import h5py

    index_path = out / f"index.part{i}of{n}.jsonl"
    done = set()
    if index_path.exists():
        done = {json.loads(line)["id"] for line in index_path.read_text().splitlines()}
    by_episode = {}
    for r in records:
        by_episode.setdefault((r["stage"]["task"], int(r["stage"]["episode"])), []).append(r)
    t0, count, skipped = time.time(), 0, []
    with open(index_path, "a") as index:
        for (task, episode), recs in sorted(by_episode.items()):
            recs = [r for r in recs if r["stage"]["id"] not in done]
            if not recs:
                continue
            with h5py.File(hdf5_path(args.raw_root, task, episode)) as h5:
                rows = len(h5["action/left_ee_poses"])
                actions = np.concatenate(
                    [
                        h5["action/left_ee_poses"][:],
                        h5["action/left_ee_joint_states"][:],
                        h5["action/right_ee_poses"][:],
                        h5["action/right_ee_joint_states"][:],
                    ],
                    axis=1,
                ).astype(np.float32)
                colors = {cam: h5[f"vision/{cam}/colors"] for cam in CAMS.values()}
                for r in recs:
                    stage = r["stage"]
                    start, end = int(stage["start"]), min(int(stage["end"]), rows)
                    ids = frame_ids(start, end)
                    lrich = json.loads((Path(r["steer"]) / "L_rich.json").read_text())["command"]
                    text = (lrich or {}).get("text", {}).get("content") or stage.get("instruction")
                    if ids is None or not text:
                        skipped.append((stage["id"], "too_short" if ids is None else "no_text"))
                        continue
                    sample = {"latents": {}}
                    for key, cam in CAMS.items():
                        frames = decode_jpegs([colors[cam][j] for j in ids])
                        hw = HEAD_HW if cam == "cam_head" else WRIST_HW
                        lat = enc.video(frames, hw)
                        c, f, h, w = lat.shape
                        sample["latents"][key] = dict(
                            latent=lat.permute(1, 2, 3, 0).reshape(-1, c).contiguous(),
                            latent_num_frames=f,
                            latent_height=h,
                            latent_width=w,
                            video_num_frames=len(ids),
                            video_height=hw[0],
                            video_width=hw[1],
                        )
                    images, status = prefix_images(r["steer"], draw)
                    sample["prefix"] = {
                        k: enc.video(np.asarray(img)[None], HEAD_HW)[:, 0]
                        for k, img in images.items()
                    }
                    sample.update(
                        frame_ids=ids,
                        start_frame=start,
                        end_frame=end,
                        actions=actions[start:end],
                        text=text,
                        text_key=text_key(text),
                        ori_fps=15,
                        fps=15 // STRIDE,
                    )
                    tpath = out / "text" / f"{sample['text_key']}.pt"
                    if not tpath.exists():
                        torch.save(enc.text(text), tpath)
                    spath = out / "samples" / task / f"{stage['id']}.pt"
                    spath.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(sample, spath)
                    index.write(
                        json.dumps(
                            dict(
                                id=stage["id"],
                                task=task,
                                episode=episode,
                                stage=stage["stage"],
                                start=start,
                                end=end,
                                frames=len(ids),
                                text=text,
                                text_key=sample["text_key"],
                                prefix=sorted(sample["prefix"]),
                                status=status,
                                arms=stage.get("arms"),
                                file=str(spath.relative_to(out)),
                            )
                        )
                        + "\n"
                    )
                    index.flush()
                    count += 1
            if count and count % 50 < len(recs):
                print(f"[{i}/{n}] {count} samples, {time.time() - t0:.0f}s", flush=True)
    (out / f"skipped.part{i}of{n}.json").write_text(json.dumps(skipped, indent=1))
    print(f"[{i}/{n}] done: {count} samples, {len(skipped)} skipped, {time.time() - t0:.0f}s")


def load_bench_language(bench_root):
    """bench's xsteer.primitives.lcoord (needs xsteer importable: the lingbot env has it)."""
    sys.path.insert(0, str(bench_root))
    from xsteer.primitives.lcoord import lcoord_sentence_from_report

    return lcoord_sentence_from_report


def lcoord(args):
    out = Path(args.output)
    sentence_of = load_bench_language(args.bench)
    wanted = {json.loads(x)["id"] for x in (out / "index.jsonl").read_text().splitlines()}
    rows, empty = [], 0
    for r in stage_records(args.run):
        stage = r["stage"]
        if stage["id"] not in wanted:
            continue
        report = json.loads((Path(r["steer"]) / "steer.json").read_text())
        text = sentence_of(
            report,
            stage["stage"],
            object_label=stage.get("object_label"),
            destination_label=stage.get("destination_label"),
            instruction=stage.get("instruction") or "",
        )
        empty += not text
        rows.append(dict(id=stage["id"], text=text, text_key=text_key(text) if text else None))
    enc = Encoder(args.model, f"cuda:{args.device}" if args.device.isdigit() else args.device)
    for row in rows:
        path = out / "text" / f"{row['text_key']}.pt"
        if row["text"] and not path.exists():
            torch.save(enc.text(row["text"]), path)
    (out / "lcoord.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    print(f"lcoord.jsonl: {len(rows)} of {len(wanted)} samples, {empty} without marks")


def merge(args):
    out = Path(args.output)
    lines = []
    for p in sorted(out.glob("index.part*.jsonl")):
        lines += [json.loads(x) for x in p.read_text().splitlines()]
    seen = {}
    for x in lines:
        seen[x["id"]] = x
    rows = [seen[k] for k in sorted(seen)]
    (out / "index.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    tasks = sorted({x["task"] for x in rows})
    print(
        f"index.jsonl: {len(rows)} samples, {len(tasks)} tasks, "
        f"{sum(x['frames'] for x in rows)} video frames"
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--run", required=True, help="g1 run dir (contains run*/<task>/manifest.json)")
    c.add_argument("--raw-root", required=True, help="official demo_clean in bench raw layout")
    c.add_argument("--model", required=True, help="LingBot-VA checkpoint dir (vae/, text_encoder/)")
    c.add_argument("--bench", required=True, help="repository root (g1 drawing)")
    c.add_argument("--output", required=True)
    c.add_argument("--shard", default="1/1")
    c.add_argument("--device", default="0")
    c.add_argument("--tasks", nargs="*")
    c.add_argument("--limit", type=int, default=0)
    m = sub.add_parser("index")
    m.add_argument("--output", required=True)
    t = sub.add_parser("lcoord", help="add the text-coordinate sentence of every sample")
    t.add_argument("--run", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--bench", required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--device", default="0")
    args = ap.parse_args()
    {"convert": convert, "index": merge, "lcoord": lcoord}[args.cmd](args)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
