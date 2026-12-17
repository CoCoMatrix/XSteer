"""Serve a frozen Iterate policy using Bench's standard chunk and observe protocol."""

import argparse
import json
from pathlib import Path

from xsteer.serving.server import PolicyServer


class TextCondition:
    """Pass the original goal and its A summary to the model on every B observation."""

    def __init__(self, model, source):
        self.model = model
        self.instruction = source["instruction"]
        self.text = self.instruction + " Previous episode: " + source["summary"]

    def describe(self):
        return self.model.describe()

    def reset(self, **kwargs):
        return self.model.reset(**kwargs)

    def observation(self, obs):
        if obs["instruction"] != self.instruction:
            raise ValueError("A summary belongs to a different task instruction")
        return dict(obs, instruction=self.text)

    def act(self, obs):
        return self.model.act(self.observation(obs))

    def observe(self, obs):
        return self.model.observe(self.observation(obs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05", "longwam"), required=True)
    parser.add_argument("--platform", choices=("robotwin", "robocasa365"), required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--eval-config", type=Path)
    parser.add_argument("--history", required=True, type=Path)
    visual = parser.add_mutually_exclusive_group()
    visual.add_argument("--text", type=Path, help="Summary of this instance's own A")
    visual.add_argument("--warm-start", type=Path)
    visual.add_argument("--persistent", type=Path)
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()
    if args.model == "pi05":
        if not args.tokenizer or args.warm_start or args.persistent:
            parser.error("pi05 requires its tokenizer and supports native and text conditions")
        from policies.pi05_lerobot.model import Model

        config = dict(
            robot=args.platform,
            checkpoint_path=str(args.checkpoint),
            tokenizer_path=str(args.tokenizer),
            replan_steps=10,
            device="cuda",
        )
    else:
        if not args.eval_config:
            parser.error("Long-WAM requires the benchmark eval YAML from its inference package")
        from policies.longwam_native.model import Model

        config = dict(
            checkpoint=str(args.checkpoint / "model.pt"),
            stats=str(args.checkpoint / "dataset_stats.json"),
            model_config=str(
                Path(__file__).resolve().parents[1] / "configs/iterate" / (args.platform + ".yaml")
            ),
            eval_config=str(args.eval_config),
        )
        if args.warm_start:
            config["visual_request"] = str(args.warm_start)
        if args.persistent:
            config["persistent_request"] = str(args.persistent)
    config["history_root"] = str(args.history)
    model = Model(config)
    if args.text:
        model = TextCondition(model, json.loads(args.text.read_text()))
    PolicyServer(model, "127.0.0.1", args.port).serve_forever()


if __name__ == "__main__":
    main()
