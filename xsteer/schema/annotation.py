"""Per-episode steering annotations derived from training trajectories."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from xsteer.conventions import INTERFACE_VERSION
from xsteer.schema.command import Arm

ObjectGT = Literal["gt", "near_gt", "approx", "none"]


class Event(BaseModel):
    t: int
    arm: Arm
    kind: Literal["grasp", "release", "press", "open", "close"]
    object_id: str | None = None
    ee_pos_world: tuple[float, float, float]  # TCP position at the event


class Segment(BaseModel):
    arms: list[Arm] = Field(min_length=1, max_length=2)
    t_start: int
    t_end: int  # exclusive
    subtask: str
    stage: str | None = None
    target_ids: list[str] = Field(default_factory=list)


class CameraModel(BaseModel):
    name: str
    width: int
    height: int
    K: list[list[float]]  # 3x3 intrinsics
    T_world_cam: list[list[float]]  # 4x4, OpenCV convention (static cameras)


class EpisodeAnnotation(BaseModel):
    platform: str
    episode_id: str
    task: str
    source_seed: int | None = None
    object_gt: ObjectGT  # quality of object-side annotations on this platform
    events: list[Event]
    segments: list[Segment]
    cameras: list[CameraModel]
    # npz with per-frame arrays. Annotation reads ee_pose/<arm> (T,7), T_world_cam/<camera>
    # (T,4,4), object_center/<id> (T,3), contact/<arm>/<id> (T,) and grasp/<arm>/<id> (T,).
    # Optional: gripper/<arm> (T,), object_pose/<id> (T,7).
    geometry_uri: str
    # Provenance: which code produced this annotation.
    git_commit: str
    interface_version: str = INTERFACE_VERSION
