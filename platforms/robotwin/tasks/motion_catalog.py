"""Nine Motion candidates from the RoboTwin Instruct development plan."""

# ID, mother, primitive, scene variants, instructions. Variants are different scenes.
MOTION = (
    (
        "RT-MOT-001",
        "place_fan",
        "trajectory",
        ("left", "right"),
        (
            "Without touching the divider, pick up the fan and carry it through the "
            "left passage onto the center of the mat, facing straight toward the "
            "robot. Finish with both grippers fully open.",
            "Without touching the divider, pick up the fan and carry it through the "
            "right passage onto the center of the mat, facing straight toward the "
            "robot. Finish with both grippers fully open.",
        ),
    ),
    (
        "RT-MOT-002",
        "move_playingcard_away",
        "trajectory",
        ("near", "far"),
        (
            "Without touching the obstacle, pick up the cards and carry them outward "
            "through the passage closer to the robot onto the mat. Finish with both "
            "grippers fully open.",
            "Without touching the obstacle, pick up the cards and carry them outward "
            "through the passage farther from the robot onto the mat. Finish with both "
            "grippers fully open.",
        ),
    ),
    (
        "RT-MOT-003",
        "put_object_cabinet",
        "trajectory",
        ("left", "right"),
        (
            "Open the drawer, pick up the object and carry it around the divider's "
            "left side without touching the divider, and put it fully inside the "
            "drawer. Finish with both grippers fully open.",
            "Open the drawer, pick up the object and carry it around the divider's "
            "right side without touching the divider, and put it fully inside the "
            "drawer. Finish with both grippers fully open.",
        ),
    ),
    (
        "RT-MOT-004",
        "press_stapler",
        "arm",
        ("left", "right"),
        (
            "Keep supporting the loaded tray with the right arm and press the "
            "stapler with the free left arm.",
            "Keep supporting the loaded tray with the left arm and press the "
            "stapler with the free right arm.",
        ),
    ),
    (
        "RT-MOT-005",
        "turn_switch",
        "arm",
        ("left", "right"),
        (
            "Move the switch to its target position using only the left arm; keep "
            "the right arm still.",
            "Move the switch to its target position using only the right arm; keep "
            "the left arm still.",
        ),
    ),
    (
        "RT-MOT-006",
        "stamp_seal",
        "arm",
        ("right", "left"),
        (
            "Use only the right arm to pick up the seal and place it upright in the "
            "center of the colored square (within about 1 cm), without touching the "
            "fixed guard. Finish with both grippers fully open.",
            "Use only the left arm to pick up the seal and place it upright in the "
            "center of the colored square (within about 1 cm), without touching the "
            "fixed guard. Finish with both grippers fully open.",
        ),
    ),
    (
        "RT-MOT-007",
        "place_phone_stand",
        "grasp_point",
        ("top",),
        (
            "Grasp the phone by its top end, insert the bottom into the narrow "
            "stand slot, and release it securely. Complete the task without "
            "regrasping.",
        ),
    ),
    (
        "RT-MOT-008",
        "place_shoe",
        "grasp_point",
        ("heel",),
        (
            "Grasp the shoe by the heel, insert it toe first under the low cover onto "
            "the center of the mat without touching the cover, and release it. "
            "Complete the task without regrasping. Finish with both grippers fully open.",
        ),
    ),
    (
        "RT-MOT-009",
        "beat_block_hammer",
        "grasp_point",
        ("distal",),
        (
            "Grip the handle at its far end and tap the block inside the guard with "
            "the hammer head. Complete the task without regrasping.",
        ),
    ),
    (
        "RT-MOT-010",
        "place_container_plate",
        "trajectory",
        ("left", "right"),
        (
            "Lift the bowl over the low wall and place it in the center of the plate. "
            "Do not let the grippers, arms, or bowl touch the wall at any time. Finish "
            "with both grippers fully open.",
            "Lift the bowl over the low wall and place it in the center of the plate. "
            "Do not let the grippers, arms, or bowl touch the wall at any time. Finish "
            "with both grippers fully open.",
        ),
    ),
)

# Only implemented classes are executable; the remaining designs stay in this catalog.
# Reviewed 2026-11-23: 004/005 (arm fixed by the instruction, not by the scene) and
# 007/009 (grasp precision beyond a plausible policy) were dropped.
IMPLEMENTED = {
    "RT-MOT-001",
    "RT-MOT-002",
    "RT-MOT-003",
    "RT-MOT-006",
    "RT-MOT-008",
    "RT-MOT-010",
}
