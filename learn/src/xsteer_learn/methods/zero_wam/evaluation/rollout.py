"""Run the XSteer policy loop. Keep simulators and model dependencies separate."""
import hashlib
import json
import numpy as np
from xsteer.interface.policy_eval import EvalConfig, LocalTransport, PolicyModel, RemoteS1, run_episode
from xsteer.schema.suite import Suite

from .plan import check, check_text, relative_file, sha
from .results import result_path, store, validate
from .worker import Worker


class Policy(PolicyModel):
    observe_every_step = True

    def __init__(self, spec, worker):
        super().__init__({})
        self.spec, self.worker, self.action_type = spec, worker, spec.ACTION

    def reset(self, seed=None):
        check(self.row["seed"] == seed, "Wrong reset seed")
        self.initial = self.audit = None
        self.history = []

    def frame(self, obs):
        spec = self.spec
        frame = {}
        for name, key in spec.CAMERAS.items():
            pixels = np.asarray(obs["images"][name])
            check(pixels.dtype == np.uint8 and pixels.ndim == 3 and pixels.shape[-1] == 3, "Expected RGB")
            if spec.RESIZE_AREA:
                import cv2
                pixels = cv2.resize(pixels, spec.SIZE[::-1], interpolation=cv2.INTER_AREA)
            frame[key] = pixels.copy()
        return frame

    def observe(self, obs):
        self.history.append(self.frame(obs))

    def act(self, obs):
        row = self.row
        self.observe(obs)
        start = None
        if self.initial is None:
            self.initial = {k: np.asarray(v).copy() for k, v in obs["state"].items()}
            text = obs.get("instruction")
            if text is None and row["split"] == "standard":
                text = row["instruction"]
            self.text = check_text(text, row["instruction"])
            self.obs_hashes = {k: hashlib.sha256(v.tobytes()).hexdigest()
                               for k, v in self.history[0].items()}
            start = [row["seed"], self.text, str(self.video), row["video_sha256"]]
        elif obs.get("instruction") is not None:
            check_text(obs["instruction"], self.text)
        values, audit = self.worker.predict(self.history, start)
        self.history = []
        if start:
            check(audit and audit["instruction"] == self.text, "Wrong active condition")
            self.audit = dict(audit, observation_sha256=self.obs_hashes)
        return [self.spec.command(a, self.initial) for a in values]


def run(args, plan, entries, spec, metadata, assets):
    check(args.world_size > 0 and 0 <= args.rank < args.world_size, "Invalid worker rank")
    suite = Suite.model_validate_json(args.suite.read_bytes())
    index = {e.entry_id: e for e in suite.entries}
    store(args.output / "run.json", metadata)
    env = worker = None
    try:
        for row in plan["episodes"][args.rank::args.world_size]:
            dest = result_path(args.output, row)
            if dest.exists():
                validate(json.loads(dest.read_bytes()), row, metadata)
                continue
            key, seed = row["entry_id"], row["seed"]
            video = relative_file(args.demos, row["video"])
            check(sha(video) == row["video_sha256"], "Changed demonstration")
            if worker is None:
                worker = Worker(args.policy_python, args.slug, assets)
                model = Policy(spec, worker)
                s1 = RemoteS1(LocalTransport(model))
                env, io = spec.environment()
            model.row, model.video = row, video
            entry = index[key]
            try:
                outcome = run_episode(env, entry, seed, s1, EvalConfig(max_steps=entry.max_steps), io=io)
            except Exception as error:
                if not getattr(spec, "unstable_reset", lambda e: False)(error):
                    raise
                store(result_path(args.output, row, "unstable"), dict(entry_id=key, seed=seed))
                # Closing the Isaac app here terminates the entire worker.
                env._close_env()
                continue
            record = {k: v for k, v in row.items() if k not in ("video", "instruction")}
            record.update(run=metadata, input=model.audit, success=outcome.success, rubric=outcome.rubric,
                          steps=outcome.steps, calls=outcome.s1_calls, wall_s=outcome.wall_s)
            validate(record, row, metadata)
            store(dest, record)
            print(key, seed, outcome.success, flush=True)
    finally:
        try:
            if worker is not None:
                worker.close()
        finally:
            if env is not None and hasattr(env, "close"):
                env.close()
            elif env is not None and getattr(env, "env", None) is not None:
                env.env.close()
