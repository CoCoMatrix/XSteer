"""GR1 evaluation port derived from the shared training action contract."""
import importlib.util
from pathlib import Path
from evaluation.actions import pack
from evaluation.plan import check

spec = importlib.util.spec_from_file_location(
    "gr1_contract", Path(__file__).resolve().parents[1] / "code" / "action_contract.py")
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)

PLATFORM = "robocasa_gr1"
WINDOW, CHUNK, ACTIONS_PER_FRAME = 64, 2, 4
SIZE = (128, 128)
CAMERAS = {"head": "observation.images.ego_view"}
SLOTS = contract.SLOTS
ACTION = "joint"
RESIZE_AREA = True


def statistics(data):
    check(data["raw_indices"] == contract.RAW and data["model_slots"] == SLOTS,
          "Action statistics do not match the GR1 training layout")
    return pack(SLOTS, data)


def command(a, initial):
    # VA_Server has already selected and denormalized the 29 supervised channels.
    return dict(left_gripper=a[:6], right_gripper=a[6:12], left_joint_pos=a[12:19],
                right_joint_pos=a[19:26], waist_joint_pos=a[26:29])


def environment():
    from platforms.robocasa_gr1.adapter import RoboCasaGR1Adapter
    from platforms.robocasa_gr1.policy_io import RoboCasaGR1PolicyIO
    env = RoboCasaGR1Adapter()
    return env, RoboCasaGR1PolicyIO(env)
