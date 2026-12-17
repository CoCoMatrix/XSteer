"""Start Isaac Sim once per process, before anything imports isaaclab or robolab."""

from __future__ import annotations

import argparse

_APP = None


def app():
    global _APP
    if _APP is None:
        import cv2  # noqa: F401  (RoboLab imports cv2 before isaaclab)
        from isaaclab.app import AppLauncher

        parser = argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(parser)
        args, _ = parser.parse_known_args([])
        args.headless = True
        args.enable_cameras = True
        _APP = AppLauncher(args).app
        # Isaac Sim can hang in its own shutdown hooks after the work is done; leave at once
        # (atexit runs last-registered first, so this precedes Kit's handlers).
        import atexit
        import os
        import sys

        code = [0]
        real_exit = sys.exit

        def _record_exit(status=0):
            code[0] = status if isinstance(status, int) else (0 if status is None else 1)
            real_exit(status)

        sys.exit = _record_exit
        atexit.register(lambda: (sys.stdout.flush(), sys.stderr.flush(), os._exit(code[0])))
    return _APP
