"""Serve policies/<name>/ over websocket.

python scripts/serve_policy.py --policy demo --port 8000
"""

import argparse
import logging

from xsteer.serving.load import load_model, parse_overrides
from xsteer.serving.server import PolicyServer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, help="name under policies/ or a directory")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--set",
        nargs="+",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="override deploy.yml keys",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # The model loads before the port opens; clients retry until it does.
    model = load_model(args.policy, parse_overrides(args.set))
    PolicyServer(model, args.host, args.port).serve_forever()


if __name__ == "__main__":
    main()
