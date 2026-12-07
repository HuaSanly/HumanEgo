"""Serving data contracts. Poses use metres in the left rectified optical frame."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ObjectState:
    """Object pose and local keypoints; preserves the original policy container."""

    T_in_cam: np.ndarray  # (4, 4), object -> camera
    kpts_local: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    grasp_center_local: np.ndarray | None = None  # (3,), float32, object frame
    grasp_center_info: dict[str, Any] | None = None


@dataclass(frozen=True)
class StereoFrame:
    """One synchronized rectified pair, each RGB uint8 (480, 640, 3).

    capture_time_ns is the original source timestamp, not a server deadline.
    """

    left_rgb: np.ndarray
    right_rgb: np.ndarray
    capture_time_ns: int = 0


@dataclass(frozen=True)
class RobotState:
    """Measured EE pose (4, 4) and gripper: 0 open, 1 closed."""

    T_ee_in_cam: np.ndarray
    gripper: float


@dataclass(frozen=True)
class Observation:
    """Stereo and measured robot state from the same capture."""

    frame: StereoFrame
    robot: RobotState | None = None
    robots: dict[str, RobotState] = field(default_factory=dict)
    arm_active: dict[str, bool] = field(default_factory=dict)

    def __post_init__(self):
        if self.robot is not None and not self.robots:
            object.__setattr__(self, "robots", {"right": self.robot})
        if self.robot is None and len(self.robots) == 1:
            object.__setattr__(self, "robot", next(iter(self.robots.values())))
        if not self.arm_active:
            object.__setattr__(self, "arm_active", dict.fromkeys(self.robots, True))


@dataclass
class SceneState:
    """Current entities and an independent, fixed episode reference.

    reference_anchor must own a copy of the initial model anchor pose; moving an
    object must never update this reference. hand_in_cam uses the MODEL hand
    convention, after applying T_EE_from_hand to the measured EE pose.
    """

    objects: dict[str, ObjectState]
    reference_anchor: ObjectState
    hand_in_cam: np.ndarray
    gripper: float
    latched_object: str | None = None
    T_object_in_hand: np.ndarray | None = None
    last_seen: dict[str, float] = field(default_factory=dict)
    relocalization_started: dict[str, float] = field(default_factory=dict)
    model_anchor_key: str = "obj1"


@dataclass(frozen=True)
class PreparedObservation:
    """Perception result consumed by the original ICTPolicy methods.

    Each active side has a BGR training canvas and matching (3, 3) intrinsics.
    The single-arm fields are aliases for the sole side.
    """

    frame: StereoFrame
    scene: SceneState | None = None
    clean_bgr: np.ndarray | None = None
    K: np.ndarray | None = None
    scenes: dict[str, SceneState] = field(default_factory=dict)
    clean_bgrs: dict[str, np.ndarray] = field(default_factory=dict)
    Ks: dict[str, np.ndarray] = field(default_factory=dict)
    active_sides: tuple[str, ...] = ()

    def __post_init__(self):
        if self.scene is not None and not self.scenes:
            object.__setattr__(self, "scenes", {"right": self.scene})
            object.__setattr__(self, "clean_bgrs", {"right": self.clean_bgr})
            object.__setattr__(self, "Ks", {"right": self.K})
            object.__setattr__(self, "active_sides", ("right",))
        elif len(self.scenes) == 1:
            side = next(iter(self.scenes))
            object.__setattr__(self, "scene", self.scenes[side])
            object.__setattr__(self, "clean_bgr", self.clean_bgrs.get(side))
            object.__setattr__(self, "K", self.Ks.get(side))
