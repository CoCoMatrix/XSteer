"""Offline contract tests. No weights, simulator assets, or remote services are required."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from .actions import executable
from .plan import build, check_text, select, sha, verify_plan
from .results import store, result_path, summarize
from .worker import SLUGS, adapter, send_images, read_images, receive


class Tests(unittest.TestCase):
    def test_actions(self):
        for slug in SLUGS:
            spec = adapter(slug)
            shape = (len(spec.SLOTS), spec.CHUNK, spec.ACTIONS_PER_FRAME)
            values = np.arange(np.prod(shape)).reshape(shape)
            first = executable(values, spec, True)
            second = executable(values, spec, False)
            np.testing.assert_array_equal(first[0], values[:, -1, 0])
            np.testing.assert_array_equal(second[0], values[:, 0, 0])
            self.assertEqual(len(first), spec.ACTIONS_PER_FRAME)
            self.assertEqual(len(second), spec.CHUNK * spec.ACTIONS_PER_FRAME)
            with self.assertRaises(ValueError):
                executable(np.full(shape, np.nan), spec, False)

    def test_gr1(self):
        spec = adapter("robocasa_gr1")
        raw = np.arange(44, dtype=float)[None]
        raw[:, spec.contract.FIXED] = 0
        action = spec.command(spec.contract.extract(raw)[0], {})
        for field, ids in [("left_joint_pos", slice(0, 7)), ("right_joint_pos", slice(22, 29)),
                           ("left_gripper", slice(7, 13)), ("right_gripper", slice(29, 35)),
                           ("waist_joint_pos", slice(41, 44))]:
            np.testing.assert_array_equal(action[field], raw[0, ids])
        with self.assertRaises(ValueError):
            spec.statistics(dict(model_slots=[], raw_indices=[]))

    def test_mobile(self):
        spec = adapter("robocasa365")
        values = np.linspace(-1., 1., 12)
        np.testing.assert_allclose(spec.native(spec.command(values, {})), np.r_[values[5:], values[:5]])

    def test_libero(self):
        spec = adapter("libero")
        out = spec.command(np.ones(7), {})
        np.testing.assert_allclose(out["delta_pose"], [0.05] * 3 + [0.5] * 3)
        self.assertEqual(out["gripper"].item(), 0)

    def test_dojo(self):
        spec = adapter("robodojo")
        out = spec.command(np.r_[np.arange(12), 0.3, 0.7], {})
        np.testing.assert_array_equal(out["right_joint_pos"], np.arange(6, 12))
        self.assertAlmostEqual(out["left_gripper"].item(), 0.3)

    def test_twin(self):
        spec = adapter("robotwin")
        state = {s + "_ee_pose": np.array([1., 2., 3., 0., 0., 0., 1.]) for s in ("left", "right")}
        out = spec.command(np.tile([0.5, 0., 0., 0., 0., 0., 1., 1.], 2), state)
        np.testing.assert_allclose(out["left_ee_pose"], [1.5, 2., 3., 0., 0., 0., 1.])
        self.assertEqual((spec.WINDOW, spec.CHUNK), (64, 2))

    def test_instruction(self):
        for value in ("", None, "Follow the demonstration."):
            with self.assertRaises(ValueError):
                check_text(value)
        with self.assertRaises(ValueError):
            check_text("Place it on the left.", "Place it on the right.")

    def test_wire(self):
        images = [{"eye": np.arange(60, dtype=np.uint8).reshape(4, 5, 3)}]
        buf = io.BytesIO()
        send_images(buf, images, None)
        buf.seek(0)
        shapes, start = receive(buf)
        self.assertIsNone(start)
        np.testing.assert_array_equal(read_images(buf, shapes)[0]["eye"], images[0]["eye"])

    def test_standard(self):
        def entry(name, split):
            return dict(platform="libero", entry_id=name, task="cup", base_task="cup",
                        instruction="Pick up the cup.", eval_seeds=[1, 2], split=split)

        with TemporaryDirectory() as base:
            d = Path(base)
            suite = dict(platform="libero", entries=[entry("cup", "standard")])
            variants = dict(platform="libero", entries=[entry("first", "motion"),
                            entry("second", "spatial"), entry("third", "composition")])
            self.assertEqual(list(select(variants, "libero", "L2")), ["second"])
            store(d / "suite.json", suite)
            store(d / "variants.json", variants)
            (d / "cup.mp4").write_bytes(b"fixture")
            args = SimpleNamespace(suite=d / "suite.json", variants=d / "variants.json", level="standard",
                                   demos=d, entries=None, bindings=None, source="human")
            plan = build("libero", args)
            verify_plan(plan, "libero", args.suite)
            self.assertEqual(len(plan["episodes"]), 2)
            store(d / "plan.json", plan)
            key = sha(d / "plan.json")
            run = dict(plan_sha256=key, attn_window=64, frame_chunk_size=1, action_per_frame=4,
                       cameras=["front", "wrist"])
            store(d / "run.json", run)
            a, b = plan["episodes"]
            audit = dict(**run, instruction=a["instruction"], video_sha256=a["video_sha256"],
                         text_sha256="text", latent_sha256="latent")
            store(result_path(d, a), dict(a, success=True, steps=1, calls=1, input=audit, run=run))
            store(result_path(d, b, "unstable"), {})
            report = summarize(d, plan, key)
            self.assertEqual(report["overall"]["scored"], 1)
            self.assertEqual(report["overall"]["unstable"], 1)
            self.assertEqual(report["standard_manner"], report["standard_target"])
            with self.assertRaises(ValueError):
                store(result_path(d, a), {})
            with self.assertRaises(ValueError):
                summarize(d, plan, "another")
            plan["episodes"].pop()
            with self.assertRaises(ValueError):
                verify_plan(plan, "libero", args.suite)


if __name__ == "__main__":
    unittest.main()
