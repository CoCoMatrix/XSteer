"""Record official ManiSkill3 motion-planning demonstrations with per-frame ground truth.

Each attempt runs the upstream solution ``mani_skill.examples.motionplanning.panda.solutions``
for the task (the same solver ``mani_skill.examples.motionplanning.panda.run`` uses) on a fixed
seed, through a wrapper that records every control step. Nothing in the scene is set by hand:
the solver only sends ``pd_joint_pos`` actions. After the solver returns, the last action is
held for ``--idle`` steps so released objects can settle; the episode is kept when the native
``success`` is true at the last recorded frame.

Deviations from the upstream defaults, all generic (no task branches), so that the training
frames look like the XSteer benchmark frames (platforms/maniskill3/tasks/scene_env.py):
  - robot ``panda_wristcam``; sensors 224x224;
  - ``base_camera`` at the benchmark pose look_at([0.3, 0, 0.6] -> [-0.1, 0, 0.1]), fov pi/2,
    for every task (upstream PlaceSphere, PullCube and StackPyramid use other poses);
  - objects the task hides from the sensors (PickCube's goal) are shown, as in the benchmark.

Frame t is the observation after t control steps (t = 0 is the reset observation), so an
episode with N actions has T = N + 1 frames. ``action[t]`` is the action sent at frame t.

Output per attempt: <out>/<task>/status/seed_<NNNN>.json, and for kept episodes
<out>/<task>/seed_<NNNN>.npz (arrays below) next to it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = json.loads((HERE / "training_tasks.json").read_text())["tasks"]
IMAGE = 224
FRONT_EYE, FRONT_TARGET = [0.3, 0.0, 0.6], [-0.1, 0.0, 0.1]
ROBOT = "panda_wristcam"
CAMERAS = {"front": "base_camera", "wrist": "hand_camera"}


def _np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def make_env(task):
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    from mani_skill.utils import sapien_utils

    pose = sapien_utils.look_at(eye=FRONT_EYE, target=FRONT_TARGET)
    env = gym.make(
        task,
        obs_mode="rgb+segmentation",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        sim_backend="physx_cpu",
        robot_uids=ROBOT,
        sensor_configs={
            "width": IMAGE,
            "height": IMAGE,
            "base_camera": {"pose": pose, "fov": np.pi / 2, "near": 0.01, "far": 100},
        },
        max_episode_steps=100000,
    )
    return env


class Recorder:
    """Gym-like wrapper handed to the upstream solver; records every observation."""

    def __init__(self, env):
        self.env = env
        self.unwrapped = env.unwrapped
        self.frames = []
        self.actions = []
        self.infos = []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _unhide(self):
        base = self.unwrapped
        hidden = list(getattr(base, "_hidden_objects", []))
        for obj in hidden:
            obj.show_visual()
        base._hidden_objects.clear()
        return [o.name for o in hidden]

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.unhidden = self._unhide()
        if self.unhidden:
            obs = self.unwrapped.get_obs(info)
        self.frames, self.actions, self.infos = [], [], []
        self._setup()
        self._record(obs, info)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.actions.append(_np(action).reshape(-1).astype(np.float32))
        self._record(obs, info)
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------ recording
    def _setup(self):
        base = self.unwrapped
        agent = base.agent
        self.objects = {}
        for name, actor in base.scene.actors.items():
            self.objects[name] = actor
        self.links = {link.name: link for link in agent.robot.get_links()}
        # pybind wrappers are recreated on access, so match entities by their scene id.
        self.link_entity = {link._objs[0].entity.per_scene_id: n for n, link in self.links.items()}
        self.actor_entity = {a._objs[0].per_scene_id: n for n, a in self.objects.items()}
        self.left = agent.finger1_link
        self.right = agent.finger2_link
        left_names, right_names = {self.left.name}, {self.right.name}
        self.finger_side = {**{n: "left" for n in left_names}, **{n: "right" for n in right_names}}

    def _record(self, obs, info):
        base = self.unwrapped
        agent = base.agent
        names = list(self.objects)
        index = {n: i for i, n in enumerate(names)}
        robot_contact = {n: 0 for n in names}
        finger_contact = {(s, n): 0 for s in ("left", "right") for n in names}
        between = np.zeros((len(names), len(names)), dtype=bool)
        # PhysX reports the contacts of the last simulation step. At the reset frame no step has
        # run since the scene was reset, so those contacts belong to the previous episode: the
        # reset frame records no contacts and no forces.
        fresh = info is not None and len(self.frames) > 0
        for contact in base.scene.px.get_contacts() if fresh else ():
            impulse = sum((np.asarray(p.impulse) for p in contact.points), np.zeros(3))
            if np.linalg.norm(impulse) <= 1e-7:
                continue
            ids = [b.entity.per_scene_id for b in contact.bodies]
            link = [self.link_entity.get(i) for i in ids]
            actor = [self.actor_entity.get(i) for i in ids]
            for a, b in ((0, 1), (1, 0)):
                if link[a] is not None and actor[b] is not None:
                    robot_contact[actor[b]] = 1
                    side = self.finger_side.get(link[a])
                    if side:
                        finger_contact[side, actor[b]] = 1
            if actor[0] is not None and actor[1] is not None:
                between[index[actor[0]], index[actor[1]]] = True
                between[index[actor[1]], index[actor[0]]] = True
        frame = {
            "tcp_pose": _np(agent.tcp.pose.raw_pose)[0],
            "qpos": _np(agent.robot.get_qpos())[0],
            "finger_dir_left": _np(self.left.pose.to_transformation_matrix())[0, :3, 1],
            "finger_dir_right": -_np(self.right.pose.to_transformation_matrix())[0, :3, 1],
            "object_contacts": between,
        }
        for n, actor in self.objects.items():
            frame[f"obj_pose/{n}"] = _np(actor.pose.raw_pose)[0]
            frame[f"contact_robot/{n}"] = np.uint8(robot_contact[n])
            frame[f"contact_left/{n}"] = np.uint8(finger_contact["left", n])
            frame[f"contact_right/{n}"] = np.uint8(finger_contact["right", n])
            if base.scene.actors[n].px_body_type == "dynamic":
                if fresh:
                    lf = _np(base.scene.get_pairwise_contact_forces(self.left, actor))[0]
                    rf = _np(base.scene.get_pairwise_contact_forces(self.right, actor))[0]
                    grasping = bool(_np(agent.is_grasping(actor))[0])
                else:
                    lf, rf, grasping = np.zeros(3, np.float32), np.zeros(3, np.float32), False
                frame[f"force_left/{n}"] = lf
                frame[f"force_right/{n}"] = rf
                frame[f"is_grasping/{n}"] = grasping
        for key, cam in CAMERAS.items():
            data = obs["sensor_data"][cam]
            param = obs["sensor_param"][cam]
            frame[f"rgb/{key}"] = _np(data["rgb"])[0].astype(np.uint8)
            frame[f"extrinsic_cv/{key}"] = _np(param["extrinsic_cv"])[0]
            frame[f"intrinsic_cv/{key}"] = _np(param["intrinsic_cv"])[0]
        frame["seg/front"] = _np(obs["sensor_data"][CAMERAS["front"]]["segmentation"])[0, ..., 0]
        frame["seg/front"] = frame["seg/front"].astype(np.int16)
        if info is None or "success" not in info:
            info = base.evaluate()
        frame["success"] = bool(_np(info["success"]).reshape(-1)[0])
        self.frames.append(frame)

    def arrays(self):
        keys = self.frames[0].keys()
        out = {k: np.stack([f[k] for f in self.frames]) for k in keys}
        out["action"] = np.stack(self.actions) if self.actions else np.zeros((0, 8), np.float32)
        return out


def object_meta(base):
    from mani_skill.examples.motionplanning.base_motionplanner.utils import get_actor_obb

    meta = {}
    for name, actor in base.scene.actors.items():
        entry = {
            "body_type": actor.px_body_type,
            "per_scene_id": int(_np(actor.per_scene_id).reshape(-1)[0]),
        }
        try:
            obb = get_actor_obb(actor, to_world_frame=False, vis=False)
            entry["obb_local_center"] = np.asarray(obb.primitive.transform[:3, 3]).tolist()
            entry["obb_extents"] = np.asarray(obb.primitive.extents).tolist()
        except Exception as e:  # no collision mesh, e.g. visual-only markers
            entry["obb_error"] = f"{type(e).__name__}: {e}"
        meta[name] = entry
    return meta


def run_seed(env, solve, task, seed, out, idle):
    status_path = out / task / "status" / f"seed_{seed:04d}.json"
    if status_path.exists():
        return json.loads(status_path.read_text())
    rec = Recorder(env)
    started = time.monotonic()
    status = {"task": task, "seed": seed}
    try:
        res = solve(rec, seed=seed, debug=False, vis=False)
    except Exception as e:
        res = -1
        status["error"] = f"{type(e).__name__}: {e}"
    status["planner_failed"] = isinstance(res, int) and res == -1
    if not status["planner_failed"]:
        status["official_success"] = bool(_np(res[-1]["success"]).reshape(-1)[0])
    status["solver_steps"] = len(rec.actions)
    if rec.frames and rec.actions:
        hold = rec.actions[-1]
        for _ in range(idle):
            rec.step(hold)
    status["idle_steps"] = len(rec.actions) - status["solver_steps"]
    status["final_success"] = bool(rec.frames and rec.frames[-1]["success"])
    status["frames"] = len(rec.frames)
    status["seconds"] = round(time.monotonic() - started, 2)
    status["kept"] = bool(status["final_success"] and not status["planner_failed"])
    if status["kept"]:
        base = env.unwrapped
        arrays = rec.arrays()
        meta = dict(
            task=task,
            seed=seed,
            robot=ROBOT,
            control_mode="pd_joint_pos",
            sim_backend="physx_cpu",
            control_freq=float(base.control_freq),
            sim_freq=float(base.sim_freq),
            cameras=CAMERAS,
            front_camera_look_at=[FRONT_EYE, FRONT_TARGET],
            unhidden_objects=rec.unhidden,
            objects=object_meta(base),
            solver="mani_skill.examples.motionplanning.panda.solutions",
            solver_steps=status["solver_steps"],
            idle_steps=status["idle_steps"],
            official_success=status.get("official_success"),
            final_success=status["final_success"],
            language=TASKS[task]["instruction"],
            frame_convention="frame t = observation after t control steps; action[t] sent at t",
        )
        path = out / task / f"seed_{seed:04d}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
        tmp.replace(path)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(status))
    tmp.replace(status_path)
    return status


def worker(task, seeds, out, idle, gpu):
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from mani_skill.examples.motionplanning.panda.run import MP_SOLUTIONS

    env = make_env(task)
    solve = MP_SOLUTIONS[task]
    for seed in seeds:
        try:
            s = run_seed(env, solve, task, seed, out, idle)
        except Exception:
            traceback.print_exc()
            s = {"task": task, "seed": seed, "crash": True}
        print(json.dumps(s), flush=True)
    env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=sorted(TASKS))
    p.add_argument("--seeds", required=True, help="first:last (inclusive) or comma list")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--idle", type=int, default=20)
    p.add_argument("--gpu", type=int)
    args = p.parse_args()
    if ":" in args.seeds:
        a, b = map(int, args.seeds.split(":"))
        seeds = list(range(a, b + 1))
    else:
        seeds = [int(s) for s in args.seeds.split(",")]
    (args.output / args.task / "status").mkdir(parents=True, exist_ok=True)
    worker(args.task, seeds, args.output, args.idle, args.gpu)


if __name__ == "__main__":
    sys.exit(main())
