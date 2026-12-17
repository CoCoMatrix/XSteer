"""Repository-wide conventions (full table: docs/specs/interfaces.md, section 1).

Platform adapters convert native data into these conventions; core code never deals with
platform-specific frames.

- Units: meters, radians, seconds.
- Poses: xyz + quaternion in wxyz order.
- Cameras: T_world_cam (camera-to-world, 4x4) in OpenCV axes (x right, y down, z forward);
  pixels (u, v) with the origin at the top-left.
- End-effector pose = tool center point (TCP), never the flange.
- Gripper opening normalized to [0, 1], 1 = fully open.
"""

# Bump on any change to xsteer/schema or docs/specs/interfaces.md. It is written into every
# suite, annotation and result file.
INTERFACE_VERSION = "0.6"

# Arm identifiers; single-arm robots use "main". Must match xsteer.schema.command.Arm.
ARMS = ("left", "right", "main")

# Text coordinates (L-coord): integers in [0, LCOORD_SCALE] after normalizing by image size.
LCOORD_SCALE = 255

# Bandwidth limit shared by every system: a drawn trace has at most 8 anchors
# (annotation.geometry.reduce_path) plus the exact end point that rules.marks appends.
MAX_TRACE_POINTS = 9
