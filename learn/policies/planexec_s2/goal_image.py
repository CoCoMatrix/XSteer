"""Goal image for a subtask: an image model edits the current frame of the coordinate camera
(the platform's head / front camera) into its end state.

Two backends (deploy.yml goal_backend):
  openai  - the planner's OpenAI-compatible endpoint, client.images.edit (multipart upload)
  minimax - a MiniMax-style POST {base}/v1/images/edits with a JSON body and a data-URI image,
            e.g. our H3-Image service; its own address, token and CA file (see MiniMaxImageEdit)
"""

import base64
import io
import json
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

PROMPT = (
    "This is the robot's {camera_name} view. Show the same scene from the same camera viewpoint "
    "right after the robot has finished this step: {subtask}. Change only what this step "
    "changes; keep everything else, including the robot's appearance, lighting and framing."
)

# editor(png_bytes, prompt) -> image bytes (any format PIL reads)
Editor = Callable[[bytes, str], bytes]


def openai_editor(client: Any, *, model: str, size: str) -> Editor:
    def edit(png: bytes, prompt: str) -> bytes:
        source = io.BytesIO(png)
        source.name = "frame.png"  # the SDK infers the upload type from the name
        response = client.images.edit(model=model, image=source, prompt=prompt, size=size)
        data = response.data[0]
        if getattr(data, "b64_json", None):
            return base64.b64decode(data.b64_json)
        if getattr(data, "url", None):
            return urllib.request.urlopen(data.url, timeout=120).read()
        raise ValueError("image model returned no image")

    return edit


class MiniMaxImageEdit:
    """MiniMax-style image edit: POST {base_url}/v1/images/edits, JSON in, data[0].b64_json out.

    429 (all workers busy), 503 (no worker ready) and 504 (took too long) are retried with
    backoff; other errors raise with the server's base_resp.status_msg.
    """

    RETRY = (429, 503, 504)

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        model: str = "MiniMax-H3-Image",
        size: str = "auto",
        cafile: str | None = None,
        timeout: float = 200.0,
        max_retries: int = 3,
        prompt_optimizer: bool = False,
        seed: int | None = None,
        output_format: str = "png",
    ):
        self.url = base_url.rstrip("/") + "/v1/images/edits"
        self.api_key = api_key
        self.model, self.size = model, size
        self.context = ssl.create_default_context(cafile=cafile) if cafile else None
        self.timeout, self.max_retries = timeout, max_retries
        self.prompt_optimizer, self.seed, self.output_format = prompt_optimizer, seed, output_format
        self.last: dict[str, Any] = {}  # seed / revised_prompt / timing of the last reply

    def body(self, png: bytes, prompt: str) -> dict[str, Any]:
        uri = "data:image/png;base64," + base64.b64encode(png).decode()
        body = {
            "model": self.model,
            "prompt": prompt,
            "images": [{"image_url": uri}],
            "size": self.size,
            "output_format": self.output_format,
            "prompt_optimizer": self.prompt_optimizer,
        }
        if self.seed is not None:
            body["seed"] = self.seed
        return body

    def __call__(self, png: bytes, prompt: str) -> bytes:
        data = json.dumps(self.body(png, prompt)).encode()
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        # Direct connection: the service is reached without the *_PROXY variables.
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=self.context)
        )
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
            try:
                with opener.open(request, timeout=self.timeout) as response:
                    reply = json.loads(response.read())
                break
            except urllib.error.HTTPError as error:
                message = _status_msg(error)
                if error.code in self.RETRY and attempt < self.max_retries:
                    time.sleep(min(30.0, 5.0 * 2**attempt))
                    continue
                raise RuntimeError(f"image edit HTTP {error.code}: {message}") from None
        status = (reply.get("base_resp") or {}).get("status_code", 0)
        if status not in (0, 200) or not reply.get("data"):
            raise RuntimeError(f"image edit failed: {reply.get('base_resp')}")
        image = reply["data"][0]
        self.last = {
            "seed": image.get("seed"),
            "revised_prompt": image.get("revised_prompt"),
            "request_id": reply.get("request_id"),
            "total_s": (reply.get("timing") or {}).get("total_s"),
        }
        return base64.b64decode(image["b64_json"])


def _status_msg(error: urllib.error.HTTPError) -> str:
    try:
        return json.loads(error.read())["base_resp"]["status_msg"]
    except Exception:  # noqa: BLE001
        return error.reason


def _aspect(size: str) -> float | None:
    try:
        width, height = (int(v) for v in size.lower().split("x"))
        return width / height
    except ValueError:
        return None  # "auto"


def generate_goal_image(
    edit: Editor,
    frame: np.ndarray,
    subtask: str,
    path: Path,
    *,
    prompt: str | None = None,
    camera_name: str = "head camera",
    fit: str = "stretch",
    aspect: float | None = None,
) -> Path:
    """Edit `frame` into the subtask's end state and save it as PNG at the frame's size.

    fit=stretch sends the frame as is and resizes the result back (any aspect change of the
    model distorts it). fit=pad first pads the frame (edge colour) to `aspect`, the model's
    output aspect, and crops the same region out of the result, so pixel coordinates line up.
    """
    from PIL import Image

    frame = np.asarray(frame, dtype=np.uint8)
    height, width = frame.shape[:2]
    box = (0, 0, width, height)
    sent = frame
    if fit == "pad" and aspect:
        pad_w = max(0, round(height * aspect) - width)
        pad_h = max(0, round(width / aspect) - height)
        left, top = pad_w // 2, pad_h // 2
        sent = np.pad(frame, ((top, pad_h - top), (left, pad_w - left), (0, 0)), mode="edge")
        box = (left, top, left + width, top + height)
    elif fit not in ("stretch", "pad"):
        raise ValueError("fit must be stretch or pad")
    source = io.BytesIO()
    Image.fromarray(sent).save(source, "PNG")
    raw = edit(
        source.getvalue(), (prompt or PROMPT).format(subtask=subtask, camera_name=camera_name)
    )
    image = (
        Image.open(io.BytesIO(raw))
        .convert("RGB")
        .resize((sent.shape[1], sent.shape[0]), Image.LANCZOS)
    )
    image = image.crop(box)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path
