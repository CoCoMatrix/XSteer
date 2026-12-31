"""Private local pipe between a simulator and its independent Zero-WAM interpreter."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SLUGS = ("libero", "robotwin", "robodojo", "robocasa365", "robocasa_gr1")


def adapter(slug):
    if slug not in SLUGS:
        raise ValueError("Unknown adapter")
    directory = ROOT / "benchmarks" / slug / "eval"
    spec = importlib.util.spec_from_file_location(
        "evaluation.io_" + slug.replace("-", "_"), directory / "adapter.py",
        submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def send(stream, record):
    stream.write((json.dumps(record, allow_nan=False) + "\n").encode())
    stream.flush()


def receive(stream):
    line = stream.readline()
    if not line:
        raise RuntimeError("Inference worker disconnected")
    return json.loads(line)


def send_images(stream, images, start):
    shapes = [{k: v.shape for k, v in frame.items()} for frame in images]
    send(stream, [shapes, start])
    for frame in images:
        for image in frame.values():
            if image.dtype != np.uint8:
                raise ValueError("Expected RGB bytes")
            stream.write(image.tobytes())
    stream.flush()


def read_images(stream, shapes):
    result = []
    for shape in shapes:
        frame = {}
        for key, dims in shape.items():
            n = int(np.prod(dims))
            raw = stream.read(n)
            if len(raw) != n:
                raise EOFError("Incomplete image")
            frame[key] = np.frombuffer(raw, np.uint8).reshape(dims)
        result.append(frame)
    return result


class Worker:
    def __init__(self, interpreter, slug, assets):
        self.proc = subprocess.Popen([interpreter, "-B", str(Path(__file__).resolve()), slug],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            send(self.proc.stdin, assets)
            if receive(self.proc.stdout) != "ready":
                raise RuntimeError("Unexpected response")
        except BaseException:
            self.close()
            raise

    def predict(self, images, start):
        send_images(self.proc.stdin, images, start)
        values, receipt = receive(self.proc.stdout)
        return np.asarray(values, np.float32), receipt

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait()
        self.proc.stdout.close()


def serve():
    wire = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.path[:0] = [str(ROOT), str(ROOT / "core/repo")]
    from evaluation.sampler import Sampler

    source = sys.stdin.buffer
    sampler = Sampler(adapter(sys.argv[1]), receive(source))
    send(wire, "ready")
    for line in source:
        shapes, start = json.loads(line)
        actions, receipt = sampler.predict(read_images(source, shapes), start)
        send(wire, [actions.tolist(), receipt])


if __name__ == "__main__":
    serve()
