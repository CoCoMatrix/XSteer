"""Generate offline English experience from a pi05 RoboTwin episode A."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
PROMPT = (
    "Summarize this robot's own previous attempt in one short English sentence, at most 30 words. "
    "Give a concrete observed action or interaction useful on a new layout. On failure, describe "
    "the visible difficulty only if evidenced; acknowledge uncertainty if the cause is unclear. "
    "Do not give absolute coordinates, speculate about causes, or invent an expert solution. "
    "Images are chronological, each strip shows head, left wrist, right wrist. "
    "Actions are executed joint targets: left then right, six angles and one gripper per arm "
    "(larger gripper value means more open). Output only the sentence."
)


def build_inputs(record, directory, root, platform="robotwin", model="pi05"):
    cameras = CAMERAS
    prompt = PROMPT
    if platform == "robocasa365":
        prefix = "video." if model == "longwam" else ""
        cameras = [
            prefix + "robot0_" + v for v in ("agentview_left", "agentview_right", "eye_in_hand")
        ]
        prompt = PROMPT.split("Images are chronological")[0] + (
            "Images are chronological, each strip shows left, right, and wrist views. "
            "Actions are executed mobile manipulator controls: arm delta position and rotation, "
            "gripper, four base controls and mode. Output only the sentence."
        )
    history = root / record["history"]["model_inputs"]
    paths = sorted(history.glob("*.npz"))
    steps = np.array([int(p.stem) for p in paths])
    with np.load(root / record["history"]["executed_actions"]) as archive:
        times = np.r_[0.0, archive["simulation_seconds"]]
        actions = archive["executed_action"]
    targets = np.linspace(0, times[steps[-1]], min(12, len(steps)))
    selected = np.unique([np.abs(times[steps] - t).argmin() for t in targets])
    frames = []
    content = [
        {
            "type": "text",
            "text": prompt
            + "\nTask: "
            + record["instruction"]
            + "\nFinal result: "
            + ("success" if record["final_success"] else "failure"),
        }
    ]
    for i, index in enumerate(selected):
        step = int(steps[index])
        end = int(steps[selected[i + 1]]) if i + 1 < len(selected) else len(actions)
        interval = actions[step:end]
        with np.load(paths[index]) as data:
            strip = Image.fromarray(np.concatenate([data["rgb_" + cam] for cam in cameras], axis=1))
        file = directory / f"{step:06}.png"
        strip.save(file)
        caption = (
            f"Step {step}, time {times[step]:.3f}s. Following controls [{step},{end}): "
            f"first {interval[0].round(2).tolist()}, last {interval[-1].round(2).tolist()}."
        )
        content.extend([{"type": "image", "image": str(file)}, {"type": "text", "text": caption}])
        frames.append(dict(step=step, end_step=end, time=float(times[step]), file=file.name))
    return frames, content


def policy_text(raw):
    # Keep visible outcomes while dropping explicit causal guesses.
    # The raw VLM output is preserved separately.
    value = " ".join(raw.split())
    value = re.split(
        r"\s+(?:due to|because|possibly because)\s+|[,;]\s*[^,;.]*(?:may be|might be|could be)\b",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    if not value or len(value.split()) > 30:
        raise ValueError(f"Summary exceeds the English sentence budget: {value!r}")
    return value if value.endswith((".", "!", "?")) else value + "."


def main():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True, type=Path)
    parser.add_argument(
        "--root", required=True, type=Path, help="Root for relative paths in the source record"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--weights", required=True, type=Path, help="Local Qwen3-VL-4B-Instruct checkpoint"
    )
    parser.add_argument("--platform", choices=("robotwin", "robocasa365"), required=True)
    parser.add_argument("--model", choices=("longwam", "pi05"), required=True)
    args = parser.parse_args()
    record = json.loads(args.record.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    frames, content = build_inputs(record, args.output, args.root, args.platform, args.model)
    processor = AutoProcessor.from_pretrained(args.weights, local_files_only=True)
    vlm = Qwen3VLForConditionalGeneration.from_pretrained(
        args.weights, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    ).eval()
    batch = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(vlm.device)
    with torch.inference_mode():
        output = vlm.generate(**batch, do_sample=False, max_new_tokens=80)
    summary = policy_text(
        processor.decode(output[0, batch.input_ids.shape[1] :], skip_special_tokens=True)
    )
    (args.output / "summary.json").write_text(
        json.dumps(
            dict(
                instruction=record["instruction"],
                summary=summary,
                conditioned_instruction=record["instruction"] + " Previous episode: " + summary,
                frames=frames,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
