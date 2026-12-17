"""Serve a brain or an executor from its own environment.

    python scripts/serve.py <package.module:Class> --kwargs '{"checkpoint": "..."}' --port 8000

Point a system config at it with `url: ws://<host>:8000`.
"""

from __future__ import annotations

import argparse
import json

from xsteer_learn.remote import serve
from xsteer_learn.system import load_object


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("target", help="package.module:Class implementing S1Policy or S2Planner")
    p.add_argument("--kwargs", default="{}", help="JSON constructor arguments")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    model = load_object(args.target)(**json.loads(args.kwargs))
    print(f"serving {args.target} on ws://{args.host}:{args.port}", flush=True)
    serve(model, args.host, args.port)


if __name__ == "__main__":
    main()
