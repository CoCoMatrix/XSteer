"""Long-WAM synchronous reference inference through XSteer's chunk/observe API."""

from collections import deque

import numpy as np
from xsteer.interface.policy_eval import PolicyModel

from policies.native_history import ModelHistory
from policies.pi05_lerobot.model import RoboCasa365, RoboTwin


class Model(PolicyModel):
    observe_every_step = True

    def __init__(self, config):
        super().__init__(config)
        from longwam.evaluation import native_config, read_settings

        self.history = ModelHistory(config["history_root"])
        self.settings = read_settings(
            config["eval_config"],
            [f"{k}={config[k]}" for k in ("checkpoint", "model_config", "stats")],
        )
        self.language_inputs = {}
        self.visual = None
        self.platform = self.settings.benchmark
        self.prefix = int(self.settings.replan_steps)
        if self.platform == "robotwin2":
            from longwam.runtime.robotwin import RobotWinInference

            run = native_config(self.settings)
            self.settings.action_horizon = run.EVALUATION.action_horizon
            self.policy = RobotWinInference(run, self.settings)
            self.frames = deque(maxlen=self.policy.past_obs_size + 1)
            self.action_type = RoboTwin.action_type
        elif self.platform == "robocasa365":
            from longwam.inference import load_benchmark_policy

            self.policy = load_benchmark_policy(self.settings)
            self.action_type = RoboCasa365.action_type
        else:
            raise ValueError(f"Unsupported benchmark {self.platform}")

        if config.get("record_text_tokens"):

            def record_tokens(module, args):
                ids, mask = args
                self.language_inputs = {
                    "observation.language.tokens": ids.detach().cpu().numpy(),
                    "observation.language.attention_mask": mask.detach().bool().cpu().numpy(),
                }

            self.policy.model.text_encoder.register_forward_pre_hook(record_tokens)
        if config.get("persistent_request"):
            from policies.longwam_native.persistent import PersistentWindow

            self.visual = PersistentWindow(config["persistent_request"], self.policy, self.history)
        elif config.get("visual_request"):
            from policies.longwam_native.visual import VisualWarmStart

            self.visual = VisualWarmStart(config["visual_request"], self.policy)

    def reset(self, seed=None):
        if seed is None:
            raise ValueError("An episode sampling seed is required")
        self.language_inputs = {}
        self.next_step = 0
        self.history.reset(seed)
        if self.platform == "robotwin2":
            self.frames.clear()
            if self.visual:
                self.visual.reset(seed)
            self.policy.text._contexts.clear()
            self.policy.seed = seed
        else:
            self.policy.reset()
            if self.visual:
                self.visual.reset(seed)
            self.policy.policy_seed = seed

    def _step(self, obs, infer):
        if obs["step"] != self.next_step:
            raise ValueError(f"Expected control step {self.next_step}")
        chunk = None
        if self.platform == "robotwin2":
            images, state = RoboTwin.observation(obs)
            native = {"images": images, "state": state}
            tensor = self.policy._build_robotwin_image_tensor(native)
            frame = tensor[0]
            if self.visual and obs["step"] == 0:
                self.visual.initialize(self.frames, frame, obs["instruction"])
            self.frames.append(frame)
            if infer:
                if self.visual:
                    self.visual.digests = None
                    self.visual.step = obs["step"]
                chunk = self.policy._infer_action_chunk(
                    native, obs["instruction"], image_tensor=tensor, obs_frame_buffer=self.frames
                )
        else:
            from longwam.benchmarks.robocasa.contract import dataset_action_to_canonical

            raw_images, ee_first = RoboCasa365.observation(obs)
            images = {f"video.{k}": v for k, v in raw_images.items()}
            state = np.r_[ee_first[7:14], ee_first[:7], ee_first[14:]].astype(np.float32)
            if self.visual and obs["step"] == 0:
                from longwam.benchmarks.robocasa.policy import cameras_to_model_frame

                current = cameras_to_model_frame(
                    images, concat_multi_camera=self.policy.concat_multi_camera
                )
                self.visual.initialize(self.policy.history._frames, current, obs["instruction"])
            if self.visual and infer:
                self.visual.digests = None
                self.visual.step = obs["step"]
            if infer:
                chunk = self.policy.infer(
                    cameras=images, state=state, instruction=obs["instruction"]
                ).actions
            else:
                self.policy.observe(images)
            frame = self.policy.history.current
        if self.visual and infer:
            if self.visual.digests is None:
                raise RuntimeError("Visual inference bypassed the recorded VAE window")
            self.language_inputs["vae_frame_sha256"] = self.visual.digests
            self.language_inputs.update(getattr(self.visual, "metadata", {}))
        self.history.write(
            obs,
            images,
            state,
            chunk=chunk,
            encoder_frame=frame,
            model_inputs=self.language_inputs if infer else None,
        )
        self.next_step += 1
        if infer:
            if len(chunk) < self.prefix or not np.isfinite(chunk).all():
                raise ValueError("Invalid prediction")
            if self.platform == "robotwin2":
                return [
                    dict(RoboTwin.action(a), native_gripper_targets=a[[6, 13]])
                    for a in chunk[: self.prefix]
                ]
            return [
                RoboCasa365.action(dataset_action_to_canonical(a)) for a in chunk[: self.prefix]
            ]

    def act(self, obs):
        return self._step(obs, True)

    def observe(self, obs):
        self._step(obs, False)
