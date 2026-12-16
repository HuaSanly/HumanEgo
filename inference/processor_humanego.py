"""Episode perception and LeRobot processor assembly."""

from dataclasses import dataclass
import logging
from pathlib import Path
import time

import numpy as np

from lerobot.processor import DeviceProcessorStep, ProcessorStep
from lerobot.processor.factory import make_policy_processor_pipelines

from .config import ARM_SIDES, InferenceConfig
from .data_types import (
    Observation,
    PreparedObservation,
    RobotState,
    SceneState,
    StereoFrame,
)
from .diagnostics import RequestTrace, current_trace
from .perception import Perception, mirror_pose
from .rendering import render_side_scene
from .runtime_logging import request_tag

logger = logging.getLogger(__name__)


def validate_observation(observation: Observation) -> None:
    for name, image in (
        ("left", observation.frame.left_rgb),
        ("right", observation.frame.right_rgb),
    ):
        if image.shape != (480, 640, 3) or image.dtype != np.uint8:
            raise ValueError(f"{name} image must be RGB uint8 with shape (480, 640, 3)")
    sides = observation.robots.keys()
    if (
        not sides or sides - {"right", "left"} or sides != observation.arm_active.keys()
        or any(type(active) is not bool for active in observation.arm_active.values())
    ):
        raise ValueError("Each measured arm must have a boolean arm_active status")
    for side, robot in observation.robots.items():
        T = robot.T_ee_in_cam
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise ValueError(f"{side} EE pose must be finite (4,4)")
        if (
            not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-4)
        ):
            raise ValueError(f"{side} EE pose must be SE(3)")
        if not np.isfinite(robot.gripper) or not 0 <= robot.gripper <= 1:
            raise ValueError(f"{side} measured gripper must be in [0,1], 0 open and 1 closed")


def observation_from_batch(batch, arm_mode="single_right"):
    """Recover lossless RGB from the official runner's canonical float32 CHW batch."""
    sides = ARM_SIDES[arm_mode]
    size = 10 * len(sides)
    state = batch["observation.state"].detach().cpu().numpy()
    if state.shape != (1, size) or not np.isfinite(state).all():
        raise ValueError(f"observation.state must be finite [1,{size}]")
    arm_active = dict.fromkeys(sides, True)
    if arm_mode == "bimanual":
        flags = batch.get("observation.arm_active")
        if flags is None or tuple(flags.shape) != (1, 2) or not (
            ((flags == 0) | (flags == 1)).all().item()
        ):
            raise ValueError("observation.arm_active must be [1,2] with values 0 or 1")
        arm_active = dict(zip(sides, map(bool, flags[0].detach().cpu().tolist()), strict=True))

    robots = {}
    for side, values in zip(sides, state.reshape(-1, 10), strict=True):
        columns = values[3:9].reshape(3, 2)
        rotation = np.column_stack([columns, np.cross(columns[:, 0], columns[:, 1])])
        T = np.eye(4, dtype=np.float32)
        T[:3, :3], T[:3, 3] = rotation, values[:3]
        robots[side] = RobotState(T, float(values[9]))
    images = []
    for side in ("left", "right"):
        image = batch[f"observation.images.head_{side}"].detach().cpu().numpy()
        if (
            image.shape != (1, 3, 480, 640)
            or not np.isfinite(image).all()
            or image.min() < 0
            or image.max() > 1
        ):
            raise ValueError(f"Invalid canonical RGB image head_{side}")
        scaled = image[0].transpose(1, 2, 0) * 255
        rounded = np.rint(scaled)
        if not np.allclose(scaled, rounded, atol=1e-4):
            raise ValueError("Canonical image must originate from uint8 RGB")
        images.append(rounded.astype(np.uint8))
    obs = Observation(StereoFrame(*images), robots=robots, arm_active=arm_active)
    validate_observation(obs)
    return obs


class HumanEgoProcessor:
    def __init__(self, config: InferenceConfig, perception: Perception):
        self.config, self.perception = config, perception
        self.arm_mode = config.deployment.get("arm_mode", "single_right")
        self.configured_sides = ARM_SIDES[self.arm_mode]
        self.scene = None

    def __call__(self, observation: Observation) -> PreparedObservation:
        validate_observation(observation)
        if observation.robots.keys() != set(self.configured_sides):
            raise ValueError(f"Measured arms must match arm_mode {self.arm_mode}")
        start = time.perf_counter()
        active_sides = tuple(
            side for side in self.configured_sides if observation.arm_active[side]
        )
        logger.info(
            "observation_validated %s active_sides=%s arms=%s scene=%s",
            request_tag(),
            active_sides,
            {
                side: {
                    "ee_xyz_m": robot.T_ee_in_cam[:3, 3].round(5).tolist(),
                    "gripper": robot.gripper,
                }
                for side, robot in observation.robots.items()
            },
            "initialize" if self.scene is None else "update",
        )
        scene = (
            self.perception.initialize_scene(observation)
            if self.scene is None
            else self.perception.update_scene(observation, self.scene)
        )
        scenes = {self.configured_sides[0]: scene} if isinstance(scene, SceneState) else scene
        trace = current_trace()
        folder = self.config.deployment.get("diagnostic_dir")
        stamp = time.time_ns()
        single_right = self.arm_mode == "single_right"
        writer = trace
        if writer is None and folder:
            writer = RequestTrace(folder if single_right else Path(folder) / str(stamp))
        images, intrinsics = {}, {}
        if active_sides:
            clean = self.perception.erase_arms(observation.frame)
            if trace:
                trace.image("clean.png", clean)
            K = np.asarray(self.config.intrinsics["left"]["K"], np.float64)
            settings = self.config.perception["rendering"]
            for side in active_sides:
                side_scene = scenes[side]
                rendering = {}
                is_flip = side == "left"
                image, canvas_K = render_side_scene(
                    clean, side_scene, K, settings, is_flip=is_flip, diagnostics=rendering
                )
                images[side], intrinsics[side] = image, canvas_K
                hand_stats = rendering["hand"]
                log = logger.warning if hand_stats["points_drawn"] == 0 else logger.info
                log("gripper_projection %s side=%s stats=%s", request_tag(), side, hand_stats)
                if writer:
                    hand = side_scene.hand_in_cam
                    real_hand = mirror_pose(hand) if is_flip else hand
                    projection = {
                        "request": request_tag(),
                        "T_left_rect_from_EE": observation.robots[side].T_ee_in_cam.tolist(),
                        "T_left_rect_from_hand": real_hand.tolist(),
                        "gripper": side_scene.gripper,
                        "canvas_hw": list(image.shape[:2]),
                        "K_canvas": canvas_K.tolist(),
                        "rendering": rendering,
                    }
                    if is_flip:
                        projection["T_virtual_optical_from_hand"] = hand.tolist()
                    prefix = f"render_{side}"
                    if single_right:
                        prefix = "render" if trace else str(stamp)
                    writer.image(f"{prefix}_model_canvas.png", image)
                    writer.json(f"{prefix}_model_canvas.json", projection)
        self.scene = scene
        self.perception.diagnostics["processor_s"] = time.perf_counter() - start
        logger.info(
            "perception_completed %s diagnostics=%s",
            request_tag(),
            self.perception.diagnostics,
        )
        if trace or (writer and not single_right):
            scene_data = {
                side: _scene_diagnostic(state, self.config.perception["anchor_key"])
                for side, state in scenes.items()
            }
            payload = scene_data["right"] if single_right else {
                "active_sides": active_sides, "sides": scene_data
            }
            writer.json("scene.json", payload | {"diagnostics": self.perception.diagnostics})
        return PreparedObservation(
            observation.frame, scenes=scenes, clean_bgrs=images, Ks=intrinsics,
            active_sides=active_sides,
        )

    def reset(self):
        self.scene = None
        self.perception.reset()


def _scene_diagnostic(scene, placement_key):
    objects = {}
    for key, obj in scene.objects.items():
        entry = {"T_in_cam": obj.T_in_cam.tolist(), "kpts_local": obj.kpts_local.tolist()}
        if obj.grasp_center_local is not None:
            center_local = obj.grasp_center_local
            center_cam = obj.T_in_cam[:3, :3] @ center_local + obj.T_in_cam[:3, 3]
            entry["grasp_center_local"] = center_local.tolist()
            entry["grasp_center_cam"] = center_cam.tolist()
        if obj.grasp_center_info is not None:
            entry["grasp_center_info"] = obj.grasp_center_info
        objects[key] = entry
    return {
        "hand_in_cam": scene.hand_in_cam.tolist(),
        "placement_key": placement_key,
        "model_anchor_key": scene.model_anchor_key,
        "reference_anchor": scene.reference_anchor.T_in_cam.tolist(),
        "latched_object": scene.latched_object,
        "T_object_in_hand": (
            None if scene.T_object_in_hand is None else scene.T_object_in_hand.tolist()
        ),
        "gripper": scene.gripper,
        "last_seen": scene.last_seen,
        "relocalization_started": scene.relocalization_started,
        "objects": objects,
    }


@dataclass
class HumanEgoPerceptionStep(ProcessorStep):
    config: InferenceConfig

    def __post_init__(self):
        self.processor = None
        self.startup_probe_allowed = True

    def __call__(self, transition):
        batch = transition["observation"]
        task = (transition.get("complementary_data") or {}).get("task")
        arm_mode = self.config.deployment.get("arm_mode", "single_right")
        sides = ARM_SIDES[arm_mode]
        probe = (
            self.startup_probe_allowed
            and task == ["warmup"]
            and tuple(batch["observation.state"].shape) == (1, 10 * len(sides))
            and (
                arm_mode != "bimanual"
                or (
                    "observation.arm_active" in batch
                    and tuple(batch["observation.arm_active"].shape) == (1, 2)
                )
            )
            and all(not value.any().item() for value in batch.values())
        )
        if self.processor is None:
            self.processor = HumanEgoProcessor(self.config, Perception(self.config))
        processor = self.processor
        if probe:
            logger.debug("warmup_probe: startup only, no client observation")
            # Startup-only probe creates no reference, objects or actionable scene.
            zeros = np.zeros((480, 640, 3), np.uint8)
            processor.perception.stereo.estimate(StereoFrame(zeros, zeros))
            erase_arms = processor.config.perception.get("erase_arms", True)
            processor.perception.segmentation.segment(
                zeros,
                processor.config.perception["object_prompts"],
                processor.config.perception["erase_prompt"] if erase_arms else None,
            )
            if erase_arms and processor.perception.inpainter is not None:
                processor.perception.inpainter.inpaint(
                    zeros, np.ones((480, 640), bool), np.zeros((480, 640), bool)
                )
            transition["observation"] = {"observation.humanego.startup_probe": True}
        else:
            observation = observation_from_batch(batch, arm_mode)
            transition["observation"] = {
                "observation.humanego.prepared": processor(observation)
            }
        return transition

    def reset(self):
        self.startup_probe_allowed = False
        if self.processor is not None:
            self.processor.reset()

    def transform_features(self, features):
        return features


def make_humanego_pre_post_processors(config: InferenceConfig):
    return make_policy_processor_pipelines(
        [HumanEgoPerceptionStep(config)],
        [DeviceProcessorStep("cpu")],
    )
