"""planexec S2: the planner half of the planner + executor baseline.

One entry point for every planner variant; `planner` in deploy.yml picks the backend.
A backend returns the command body (text / canvas / reference slots); the wrapper adds
`t` and `trigger`, so every backend issues commands the evaluation loop accepts.

The `openai` backend asks a VLM, once per plan() call, for the current subtask and its
elements (object box, contact point, gripper traces, target point) in the view of the
coordinate camera, the platform's head / front camera (PLATFORMS), and optionally has an
image model draw the subtask's goal image. See deploy.yml for the knobs.
"""

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from xsteer.interface.policy_eval import PlannerModel


def _sibling(name: str):
    """Import a module next to this file. load_model execs model.py by path, so plain
    sibling imports do not resolve; registering in sys.modules also lets dataclasses work."""
    key = f"planexec_s2_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, Path(__file__).with_name(f"{name}.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


elements_mod = _sibling("elements")
prompting = _sibling("prompting")
goal_image_mod = _sibling("goal_image")


# Per platform: the camera S2 looks at, plans coordinates on and draws canvases on, how the
# prompts name it, and the robot's arms (bench ArmSpec names; one arm gets the single-arm
# prompt, which never mentions arms). `platform` picks a row; coord_camera / cameras /
# canvas_camera set explicitly (not null) still win. Review a platform's prompt before
# evaluating on it (scripts: print prompting.system_prompt with its row).
PLATFORMS: dict[str, dict[str, Any]] = {
    "robotwin": {"camera": "head", "camera_name": "head camera", "arms": ("left", "right")},
    "libero": {"camera": "front", "camera_name": "front camera", "arms": ("main",)},
    # center camera: the one the annotation marks are in and the S1's top slot. Training text
    # is single-arm lowercase imperative like LIBERO ("pick up the steak from the cutting
    # board", "place the bowl in the fridge", "open the right cabinet door"); reviewed
    # 2026-12-01. Navigation stages ("navigate back to the counter ...") are not prompted for:
    # the v1.0 scenes start the robot at the task's fixtures.
    "robocasa365": {"camera": "center", "camera_name": "center camera", "arms": ("main",)},
    # egoview (bench standard "head"); prompting.GR1_SYSTEM_PROMPT: the training's wording
    # (lowercase, no arm or hand named), the arm in the "arm" field; reviewed 2026-12-04
    "robocasa_gr1": {
        "camera": "head",
        "camera_name": "head camera",
        "arms": ("left", "right"),
        "prompt": "robocasa_gr1",
    },
    "robodojo": {
        "camera": "head",
        "camera_name": "head camera",
        "arms": ("left", "right"),
        "prompt": "robodojo",  # prompting.ROBODOJO_SYSTEM_PROMPT: training's wording, no arm named
    },
}


def platform_defaults(config: dict[str, Any]) -> dict[str, Any]:
    name = config.get("platform") or "robotwin"
    if name not in PLATFORMS:
        raise ValueError(f"unknown platform {name!r}; known: {sorted(PLATFORMS)}")
    return PLATFORMS[name]


class Planner(Protocol):
    def reset(self, task_context: dict[str, Any]) -> None: ...

    def plan(self, obs: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]: ...


class ScriptedPlanner:
    """Fixed subtask text and canvas marks, ignoring the scene. For wiring tests only."""

    def __init__(self, config: dict[str, Any]):
        self.mode = config.get("scripted_mode", "alternate")
        self.camera = config.get("canvas_camera") or platform_defaults(config)["camera"]
        if self.mode not in ("text", "canvas", "alternate"):
            raise ValueError(f"scripted_mode must be text, canvas or alternate, not {self.mode!r}")

    def reset(self, task_context: dict[str, Any]) -> None:
        self.calls = 0

    def plan(self, obs: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        self.calls += 1
        use_text = self.mode == "text" or (self.mode == "alternate" and self.calls % 2 == 1)
        if use_text:
            return {"text": {"level": "subtask", "content": f"scripted subtask {self.calls}"}}
        return {
            "canvas": {
                "camera": self.camera,
                "box": [0.4, 0.55, 0.6, 0.8],
                "point": [0.2, 0.6],
                "trace": [[[0.5, 0.7], [0.35, 0.6], [0.2, 0.6]]],
            }
        }


class Usage:
    """Calls, tokens, images, latency and dollars; dollars only when prices are configured."""

    def __init__(self, prices: dict[str, float | None]):
        self.prices = prices
        self.reset()

    def reset(self) -> None:
        self.calls = self.input_tokens = self.output_tokens = self.images = 0
        self.failed_calls = 0
        self.latency_s = 0.0

    def add_chat(self, usage: Any, latency: float) -> None:
        self.calls += 1
        self.latency_s += latency
        if usage is not None:
            self.input_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.output_tokens += getattr(usage, "completion_tokens", 0) or 0

    def add_image(self, latency: float) -> None:
        self.images += 1
        self.latency_s += latency

    @property
    def usd(self) -> float | None:
        p_in, p_out = self.prices.get("input_per_mtok"), self.prices.get("output_per_mtok")
        p_img = self.prices.get("per_image")
        if p_in is None or p_out is None or (self.images and p_img is None):
            return None
        cost = (self.input_tokens * p_in + self.output_tokens * p_out) / 1e6
        return cost + self.images * (p_img or 0.0)

    def to_json(self) -> dict[str, Any]:
        usd = self.usd
        return {
            "calls": self.calls,
            "failed_calls": self.failed_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "images": self.images,
            "latency_s": round(self.latency_s, 3),
            "usd": None if usd is None else round(usd, 6),
        }


class OpenAIPlanner:
    """VLM planner over an OpenAI-compatible API (chat for planning, images for goal images).

    The API key is read from the environment variable named by `api_key_env`, never from
    deploy.yml, so it cannot end up in the repository.
    """

    def __init__(self, config: dict[str, Any]):
        E = elements_mod
        self.model = config.get("model", "gpt-6.2-astra")
        key_env = config.get("api_key_env", "OPENAI_API_KEY")
        self.api_key = os.environ.get(key_env)
        if not self.api_key:
            raise ValueError(f"set the API key in the environment variable {key_env}")
        base_url_env = config.get("base_url_env", "OPENAI_BASE_URL")
        self.base_url = config.get("base_url") or os.environ.get(base_url_env) or None
        self.use_env_proxy = bool(config.get("use_env_proxy", False))

        platform = platform_defaults(config)
        self.platform_name = config.get("platform") or "robotwin"
        # free: every call writes the current subtask; fixed_list: one call before the robot
        # moves splits the task into a subtask list (training wording), later calls only
        # judge it and point at the list (prompting.PLAN_PROMPTS)
        self.plan_mode = config.get("plan_mode", "free")
        if self.plan_mode not in ("free", "fixed_list"):
            raise ValueError("plan_mode must be free or fixed_list")
        if self.plan_mode == "fixed_list":
            prompting.plan_prompt(self.platform_name)  # fails now for a platform without one
        self.camera_name = platform["camera_name"]
        self.arms = tuple(platform["arms"])
        self.prompt_style = platform.get("prompt")
        self.coord_camera = config.get("coord_camera") or platform["camera"]
        cameras = list(config.get("cameras") or [self.coord_camera])
        self.cameras = [self.coord_camera] + [c for c in cameras if c != self.coord_camera]
        self.coord_space = config.get("coord_space", "pixel")
        if self.coord_space not in E.COORD_SPACES:
            raise ValueError(f"coord_space must be one of {E.COORD_SPACES}")

        self.elements = list(config.get("elements", []))
        unknown = set(self.elements) - set(E.ELEMENTS)
        if unknown:
            raise ValueError(f"unknown elements {sorted(unknown)}; known: {list(E.ELEMENTS)}")
        self.selection = config.get("selection", "fixed")
        if self.selection not in ("fixed", "auto"):
            raise ValueError("selection must be fixed or auto")
        self.coord_output = config.get("coord_output", "lcoord")
        if self.coord_output not in ("lcoord", "canvas", "none"):
            raise ValueError("coord_output must be lcoord, canvas or none")
        self.sendable = list(self.elements)  # every element can reach S1

        self.goal_backend = config.get("goal_backend", "openai")
        if self.goal_backend not in ("openai", "minimax"):
            raise ValueError("goal_backend must be openai or minimax")
        minimax = self.goal_backend == "minimax"
        self.goal_model = config.get("goal_model") or (
            "MiniMax-H3-Image" if minimax else "gpt-image-2"
        )
        self.goal_size = config.get("goal_size") or ("1344x768" if minimax else "1536x1024")
        self.goal_fit = config.get("goal_fit") or ("pad" if minimax else "stretch")
        if self.goal_fit not in ("stretch", "pad"):
            raise ValueError("goal_fit must be stretch or pad")
        self._goal_editor = None
        if minimax and "goal_image" in self.elements:
            self._goal_editor = self._minimax_editor(config)
        self.goal_prompt = config.get("goal_prompt")
        self.goal_on_error = config.get("goal_on_error", "skip")
        if self.goal_on_error not in ("skip", "raise"):
            raise ValueError("goal_on_error must be skip or raise")
        self.goal_dir = Path(config["goal_dir"]) if config.get("goal_dir") else None
        if "goal_image" in self.elements and self.goal_dir is None:
            raise ValueError("goal_image needs goal_dir (where goal images are written)")

        self.temperature = config.get("temperature", 0.0)
        self.max_tokens = config.get("max_tokens", 1024)
        self.timeout = float(config.get("timeout_s", 60))
        self.max_retries = int(config.get("max_retries", 3))
        self.parse_retries = int(config.get("parse_retries", 1))
        self.json_mode = bool(config.get("json_mode", False))
        self.base_prompt = config.get("system_prompt")
        self.on_error = config.get("on_error", "repeat")
        if self.on_error not in ("repeat", "raise"):
            raise ValueError("on_error must be repeat or raise")
        self.max_calls = config.get("max_calls_per_episode")
        # A "failed" status re-plans the same subtask only this many steps after it was issued.
        self.retry_min_steps = int(config.get("retry_min_steps", 0))
        prices = {
            "input_per_mtok": config.get("price_input_per_mtok"),
            "output_per_mtok": config.get("price_output_per_mtok"),
            "per_image": config.get("price_per_image"),
        }
        self.log_path = Path(config["log_path"]) if config.get("log_path") else None
        self.record_dir = Path(config["record_dir"]) if config.get("record_dir") else None
        self._sent_images: dict[str, bytes] = {}

        self._client = None
        self.usage = Usage(prices)  # whole server lifetime
        self.episode_usage = Usage(prices)
        self.episodes = 0

    @property
    def client(self):
        if self._client is None:
            from openai import DefaultHttpxClient, OpenAI

            # The endpoint is reached directly; httpx would otherwise build transports for
            # every *_PROXY variable (and fail on SOCKS without socksio) even for no_proxy hosts.
            http_client = None if self.use_env_proxy else DefaultHttpxClient(trust_env=False)
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=self.max_retries,
                http_client=http_client,
            )
        return self._client

    def _minimax_editor(self, config: dict[str, Any]):
        """Goal images from a MiniMax-style endpoint (e.g. H3-Image) with its own address,
        token and CA file, each read from the environment variable named in deploy.yml."""

        def env(key: str, default: str) -> str | None:
            return os.environ.get(config.get(key) or default) or None

        base_url = config.get("goal_base_url") or env("goal_base_url_env", "H3SERVE_BASE_URL")
        token_env = config.get("goal_api_key_env") or "H3SERVE_TOKEN"
        token = os.environ.get(token_env)
        if not base_url or not token:
            raise ValueError(
                f"goal_backend=minimax needs goal_base_url (or its env) and {token_env}"
            )
        return goal_image_mod.MiniMaxImageEdit(
            base_url,
            token,
            model=self.goal_model,
            size=self.goal_size,
            cafile=config.get("goal_cafile") or env("goal_cafile_env", "H3SERVE_CAFILE"),
            timeout=float(config.get("goal_timeout_s", 200)),
            max_retries=int(config.get("goal_max_retries", 3)),
            prompt_optimizer=bool(config.get("goal_prompt_optimizer", False)),
            seed=config.get("goal_seed"),
        )

    @property
    def goal_editor(self):
        if self._goal_editor is None:  # openai backend: the planner's own endpoint
            return goal_image_mod.openai_editor(
                self.client, model=self.goal_model, size=self.goal_size
            )
        return self._goal_editor

    # ------------------------------------------------------------------- episode

    def reset(self, task_context: dict[str, Any]) -> None:
        self.task = task_context.get("instruction")
        self.current = None  # SubtaskElements of the subtask being executed
        self.last_body: dict[str, Any] | None = None
        self.issued: list[str] = []
        self.task_done = False
        self.plan_list: list[dict[str, Any]] | None = None  # fixed_list: the subtask list
        self.index: int | None = None  # fixed_list: position of self.current in plan_list
        self.episodes += 1
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.episode_id = f"{stamp}-p{os.getpid()}-e{self.episodes:03d}"
        self.episode_usage.reset()

    def plan(self, obs: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        record: dict[str, Any] = {"episode": self.episode_id, "step": obs["step"]}
        try:
            body = self._plan(obs, record)
        except Exception as error:  # noqa: BLE001 (policy: repeat the last command or raise)
            self.usage.failed_calls += 1
            self.episode_usage.failed_calls += 1
            record["error"] = f"{type(error).__name__}: {error}"
            if self.on_error == "raise":
                self._log(record)
                raise
            body = self.last_body or {
                "text": {"level": "task", "content": self.task or obs["instruction"]}
            }
            record["fallback"] = "repeat last command" if self.last_body else "task text"
        self.last_body = body
        record["command"] = without_bytes(body)
        record["usage_episode"] = self.episode_usage.to_json()
        self._log(record)
        self._record(record)
        return body

    def _plan(self, obs: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
        if self.max_calls is not None and self.episode_usage.calls >= int(self.max_calls):
            if self.last_body is None:
                raise RuntimeError("max_calls_per_episode reached before the first command")
            record["skipped"] = "max_calls_per_episode reached"
            return self.last_body
        if self.coord_camera not in obs["images"]:
            raise ValueError(f"coord camera {self.coord_camera!r} not in {sorted(obs['images'])}")
        frame = np.asarray(obs["images"][self.coord_camera])
        size = (frame.shape[1], frame.shape[0])
        if self.plan_mode == "fixed_list":
            return self._plan_fixed(obs, record, frame, size)
        reply = self._ask(obs, size, record)
        self.task_done = bool(reply.get("task_done"))
        subtask = str(reply.get("subtask") or "").strip()
        status = str(reply.get("status") or "in_progress").strip().lower()
        if self.current is None or subtask != self.current.subtask:
            new = True
        elif status == "failed":
            new = obs["step"] - self.current.t >= self.retry_min_steps
            if not new:
                record["retry_suppressed"] = f"failed within {self.retry_min_steps} steps"
        else:
            new = False
        record["reply"] = reply
        record["status"] = status
        record["new_subtask"] = new
        return self._issue(obs, record, frame, size, reply, new)

    def _plan_fixed(
        self, obs: dict[str, Any], record: dict[str, Any], frame: np.ndarray, size: tuple[int, int]
    ) -> dict[str, Any]:
        """plan_mode=fixed_list: the list on the first call, then the list item to do now.
        The reply may only stay, go one item on, or go back to an earlier pick; anything else
        is replaced by the status (done: next item, else stay) and recorded."""
        if self.plan_list is None:
            self.plan_list = self._decompose(obs, record)
        record["plan"] = self.plan_list
        reply = self._ask(obs, size, record)
        status = str(reply.get("status") or "in_progress").strip().lower()
        last = len(self.plan_list) - 1
        try:
            wanted = int(reply.get("subtask_index")) - 1
        except (TypeError, ValueError):
            wanted = None
        cur = self.index
        if cur is None:
            target = 0
        else:
            allowed = {cur, min(cur + 1, last)}
            allowed |= {i for i in range(cur) if self.plan_list[i]["stage"] == "pick"}
            target = wanted if wanted in allowed else None
            if status == "done" and target in (None, cur) and cur < last:
                target = cur + 1  # done means on to the next item
            if target is None:
                target = cur
            if target != wanted:
                record["index_overridden"] = {
                    "replied": reply.get("subtask_index"),
                    "used": target + 1,
                }
        self.task_done = bool(reply.get("task_done")) or (
            cur == last and status == "done" and target == last
        )
        if self.current is None or target != cur:
            new = True
        elif status == "failed":
            new = obs["step"] - self.current.t >= self.retry_min_steps
            if not new:
                record["retry_suppressed"] = f"failed within {self.retry_min_steps} steps"
        else:
            new = False
        record["reply"] = reply
        record["status"] = status
        record["new_subtask"] = new
        record["plan_index"] = target + 1
        if new:
            self.index = target
            item = self.plan_list[target]
            reply = dict(
                reply,
                subtask=item["subtask"],
                stage=item["stage"],
                object=item["object"],
                destination=item["destination"],
            )
            if len(self.arms) > 1 and item.get("arm"):  # the plan decides the arm too
                reply["arm"] = item["arm"]
        return self._issue(obs, record, frame, size, reply, new)

    def _decompose(self, obs: dict[str, Any], record: dict[str, Any]) -> list[dict[str, Any]]:
        """The fixed_list plan call: the task and the first images -> the subtask list."""
        system = prompting.plan_prompt(self.platform_name)
        content = [{"type": "text", "text": f"Task: {self.task or obs['instruction']}"}]
        content += self._image_content(obs)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]
        record["plan_request"] = {
            "system": system,
            "user": [c["text"] if c["type"] == "text" else "<image>" for c in content],
        }
        record["plan_replies"] = []
        for attempt in range(1 + self.parse_retries):
            text = self._chat(messages, record)
            record["plan_replies"].append(text)
            try:
                return prompting.parse_plan(
                    prompting.parse_json(text), lowercase=len(self.arms) == 1
                )
            except (ValueError, json.JSONDecodeError) as error:
                if attempt == self.parse_retries:
                    raise ValueError(f"unusable plan after {attempt + 1} tries: {error}") from None
                messages += [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": f"That reply was not usable ({error}). "
                        "Answer with the JSON object only.",
                    },
                ]
        raise AssertionError("unreachable")

    def _image_content(self, obs: dict[str, Any]) -> list[dict[str, Any]]:
        """Each planner camera's image (coordinate camera first), remembered for the record."""
        content: list[dict[str, Any]] = []
        self._sent_images = {}
        for camera in self.cameras:
            if camera not in obs["images"]:
                raise ValueError(f"camera {camera!r} not in observation {sorted(obs['images'])}")
            content.append({"type": "text", "text": f"Camera: {camera}"})
            jpeg = prompting.encode_jpeg(obs["images"][camera])
            self._sent_images[camera] = jpeg
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpeg}"}}
            )
        return content

    def _issue(
        self,
        obs: dict[str, Any],
        record: dict[str, Any],
        frame: np.ndarray,
        size: tuple[int, int],
        reply: dict[str, Any],
        new: bool,
    ) -> dict[str, Any]:
        """The command: a new subtask's elements from `reply`, else the current one's."""
        if new:
            wanted = {e for e in self.elements if e in elements_mod.COORD_ELEMENTS}
            el = elements_mod.parse_elements(
                reply,
                t=obs["step"],
                space=self.coord_space,
                size=size,
                wanted=wanted,
                arms=self.arms,
            )
            if self.selection == "auto":
                chosen = reply.get("use") or []
                chosen = chosen if isinstance(chosen, list) else []
                el.use = [e for e in self.sendable if e in chosen]
            else:
                el.use = list(self.sendable)
            el.use = [e for e in el.use if e == "goal_image" or elements_mod.has(el, e)]
            if "goal_image" in el.use:
                self._goal_image(frame, el, record)
            self.current = el
            self.issued.append(el.subtask)
            record["elements"] = el.to_json()
            self._record_subtask(record, frame, el)
        else:
            record["current_subtask_t"] = self.current.t
        return self._command(self.current, size)

    def _ask(self, obs: dict[str, Any], size: tuple[int, int], record: dict) -> dict[str, Any]:
        hint = elements_mod.coord_hint(self.coord_space, *size)
        fixed = self.plan_mode == "fixed_list"
        current_t = None if self.current is None else self.current.t
        if fixed:
            system = prompting.fixed_system_prompt(
                self.elements,
                self.selection == "auto",
                hint,
                camera_name=self.camera_name,
                arms=len(self.arms),
            )
            user = prompting.fixed_user_text(
                self.task or obs["instruction"], obs["step"], self.plan_list, self.index, current_t
            )
        else:
            system = prompting.system_prompt(
                self.elements,
                self.selection == "auto",
                hint,
                self.base_prompt,
                camera_name=self.camera_name,
                arms=len(self.arms),
                style=self.prompt_style,
            )
            user = prompting.user_text(
                self.task or obs["instruction"],
                obs["step"],
                self.issued,
                None if self.current is None else self.current.subtask,
                current_t,
            )
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        content += self._image_content(obs)
        required = "status" if fixed else "subtask"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]
        record["request"] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "system": system,
            "user": [c["text"] if c["type"] == "text" else "<image>" for c in content],
        }
        record["replies"] = []
        for attempt in range(1 + self.parse_retries):
            text = self._chat(messages, record)
            record["replies"].append(text)
            try:
                reply = prompting.parse_json(text)
                if not str(reply.get(required) or "").strip():
                    raise ValueError(f"reply has no {required}")
                return reply
            except (ValueError, json.JSONDecodeError) as error:
                if attempt == self.parse_retries:
                    raise ValueError(f"unusable reply after {attempt + 1} tries: {error}") from None
                messages += [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": f"That reply was not usable ({error}). "
                        "Answer with the JSON object only.",
                    },
                ]
        raise AssertionError("unreachable")

    def _chat(self, messages: list[dict[str, Any]], record: dict) -> str:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        started = time.monotonic()
        response = self.client.chat.completions.create(**kwargs)
        latency = time.monotonic() - started
        usage = getattr(response, "usage", None)
        for counter in (self.usage, self.episode_usage):
            counter.add_chat(usage, latency)
        record.setdefault("calls", []).append(
            {
                "latency_s": round(latency, 3),
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None),
            }
        )
        return response.choices[0].message.content or ""

    def _goal_image(self, frame: np.ndarray, el: Any, record: dict) -> None:
        path = self.goal_dir / self.episode_id / f"{el.t:05d}_goal.png"
        started = time.monotonic()
        try:
            goal_image_mod.generate_goal_image(
                self.goal_editor,
                frame,
                el.subtask,
                path,
                prompt=self.goal_prompt,
                camera_name=self.camera_name,
                fit=self.goal_fit,
                aspect=goal_image_mod._aspect(self.goal_size),
            )
            if self._goal_editor is not None and self._goal_editor.last:
                record["goal_image_meta"] = self._goal_editor.last
        except Exception as error:  # noqa: BLE001 (goal_on_error decides)
            record["goal_image_error"] = f"{type(error).__name__}: {error}"
            if self.goal_on_error == "raise":
                raise
            el.use = [e for e in el.use if e != "goal_image"]
            el.issues.append("goal image failed; not sent")
            return
        latency = time.monotonic() - started
        for counter in (self.usage, self.episode_usage):
            counter.add_image(latency)
        el.goal_image_uri = str(path.resolve())

    def _command(self, el: Any, size: tuple[int, int]) -> dict[str, Any]:
        use = set(el.use)
        text = {"level": "subtask", "content": el.subtask, "form": "natural"}
        canvas = None
        if self.coord_output == "lcoord" and use & {"box", "point", "trace", "contact"}:
            sentence = elements_mod.lcoord_text(el, use, size)
            if sentence:
                text = {"level": "subtask", "content": sentence, "form": "lcoord"}
        elif self.coord_output == "canvas":
            canvas = elements_mod.canvas_slot(el, use, self.coord_camera)
        body: dict[str, Any] = {"text": text}
        if canvas is not None:
            body["canvas"] = canvas
        if "goal_image" in use and el.goal_image_uri:
            # The bytes travel with the command (S1 may run on another machine); the path
            # stays for the record.
            body["reference"] = {
                "goal_image_uri": el.goal_image_uri,
                "goal_image": Path(el.goal_image_uri).read_bytes(),
            }
        return body

    # ------------------------------------------------------------------- records

    def _log(self, record: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def _call_dir(self, step: int) -> Path:
        return self.record_dir / self.episode_id / f"{step:05d}"

    def _record(self, record: dict[str, Any]) -> None:
        """Everything about one plan() call: the images sent, the request, the raw replies,
        the parsed reply, the command and the usage."""
        if self.record_dir is None:
            return
        import base64

        folder = self._call_dir(record["step"])
        folder.mkdir(parents=True, exist_ok=True)
        for camera, jpeg in self._sent_images.items():
            (folder / f"input_{camera}.jpg").write_bytes(base64.b64decode(jpeg))
        (folder / "result.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1, default=str)
        )
        episode = self.record_dir / self.episode_id / "episode.json"
        if not episode.exists():
            keys = ("model", "elements", "selection", "coord_output", "coord_space")
            info = {k: getattr(self, k) for k in keys}
            info |= {"task": self.task, "plan_mode": self.plan_mode, "plan": self.plan_list}
            episode.write_text(json.dumps(info, ensure_ascii=False, indent=1))

    def _record_subtask(self, record: dict[str, Any], frame: np.ndarray, el: Any) -> None:
        """For a new subtask also the drawings. canvas_<kind>.jpg: each inferred box / point /
        trace alone, drawn the standard (g1) way; canvas_sent.jpg: exactly what S1 gets in
        canvas mode (the used elements)."""
        if self.record_dir is None:
            return
        from PIL import Image
        from xsteer.primitives.canvas import canvas_jpeg
        from xsteer.schema.command import CanvasSlot

        folder = self._call_dir(el.t)
        folder.mkdir(parents=True, exist_ok=True)
        image = Image.fromarray(frame)
        drawn = {}
        for kind in elements_mod.CANVAS_ELEMENTS:
            slot = elements_mod.canvas_slot(el, {kind}, self.coord_camera)
            if slot is not None:
                (folder / f"canvas_{kind}.jpg").write_bytes(canvas_jpeg(image, CanvasSlot(**slot)))
                drawn[kind] = str(folder / f"canvas_{kind}.jpg")
        sent = elements_mod.canvas_slot(el, set(el.use), self.coord_camera)
        if self.coord_output == "canvas" and sent is not None:
            (folder / "canvas_sent.jpg").write_bytes(canvas_jpeg(image, CanvasSlot(**sent)))
            drawn["sent"] = str(folder / "canvas_sent.jpg")
        record["drawings"] = drawn


def without_bytes(value: Any) -> Any:
    """`value` with every bytes field replaced by its size, for JSON records."""
    if isinstance(value, dict):
        return {k: without_bytes(v) for k, v in value.items()}
    if isinstance(value, list):
        return [without_bytes(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    return value


# Backend name -> factory(config). Real planners register here.
PLANNERS = {"scripted": ScriptedPlanner, "openai": OpenAIPlanner}


class Model(PlannerModel):
    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        name = config.get("planner", "openai")
        if name not in PLANNERS:
            raise ValueError(f"unknown planner {name!r}; known: {sorted(PLANNERS)}")
        self.planner: Planner = PLANNERS[name](config)

    def reset(self, task_context: dict[str, Any]) -> None:
        self.planner.reset(task_context)

    def plan(self, obs: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        body = self.planner.plan(obs, history)
        return {"t": obs["step"], "trigger": "start" if not history else "interval", **body}

    def describe(self) -> dict[str, Any]:
        # identity (policy, checkpoint, config without key-like fields) goes into the results;
        # for an API planner the "checkpoint" is the model name.
        info = super().describe()
        info["planner"] = self.config.get("planner", "openai")
        if hasattr(self.planner, "model"):
            info["model"] = self.planner.model
            info["identity"]["checkpoint"] = info["identity"]["checkpoint"] or self.planner.model
        if isinstance(getattr(self.planner, "usage", None), Usage):
            info["usage"] = self.planner.usage.to_json()
        return info
