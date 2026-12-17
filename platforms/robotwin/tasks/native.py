"""Unmodified upstream RoboTwin tasks (the mother tasks of the standard track).

The adapter runs bench tasks through their ``evidence`` (success, saved with the state). A
native task gets a minimal one: success is upstream's own, as its evaluation counts it
(``eval_success``, which upstream's ``take_action`` latches from ``check_success`` in eval
mode, or ``check_success`` now); it holds no state of its own.
"""

from __future__ import annotations


class NativeEvidence:
    def __init__(self, env):
        self.env = env

    def result(self, condition=None):
        success = bool(getattr(self.env, "eval_success", False)) or bool(self.env.check_success())
        return {"success": success, "rubric": {}}


def native_class(base):
    """``base`` (an upstream ``envs.<task>.<task>`` class) with a NativeEvidence."""

    class Native(base):
        def setup_demo(self, *args, **kwargs):
            super().setup_demo(*args, **kwargs)
            self.evidence = NativeEvidence(self)

    Native.__name__ = Native.__qualname__ = base.__name__
    return Native
