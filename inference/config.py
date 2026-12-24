"""Read deployment parameters without importing policy or perception runtimes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
from sys import float_info
from typing import Any

import numpy as np
import yaml


ARM_SIDES = {
    "single_right": ("right",),
    "single_left": ("left",),
    "bimanual": ("right", "left"),
}


@dataclass(frozen=True)
class InferenceConfig:
    """Resolved paths plus the parameter groups owned by each subsystem."""

    source: Path
    policy: dict[str, Any]
    camera: dict[str, Any]
    perception: dict[str, Any]
    deployment: dict[str, Any]
    intrinsics: dict[str, Any]
    extrinsics: dict[str, Any]
    task: str | None = None
    task_source: Path | None = None


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return values


def _resolve_path(value: str, source: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{source}: expected a nonempty file path, got {value!r}")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else source.parent / path).resolve()


def _read_task(path: Path, name: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Task config not found: {path}")
    task = _read_yaml(path)
    required = {"ckpt", "anchor_key", "object_prompts"}
    optional = {
        "name", "description", "object_colors", "grasp_assist",
        "noise_seed", "noise_path", "split_key", "shared_context", "split_x_ratio",
        "pose_method", "pose_estimation", "object_update_mode",
    }
    missing = required - task.keys()
    if missing:
        raise ValueError(
            f"{path}: missing required task keys: {', '.join(sorted(missing))}"
        )
    unknown = task.keys() - required - optional
    if unknown:
        raise ValueError(
            f"{path}: unknown task keys: {', '.join(sorted(map(str, unknown)))}"
        )
    if "name" in task and task["name"] != name:
        raise ValueError(f"{path}: task name {task['name']!r} must match {name!r}")
    for key in ("object_prompts", "object_colors", "grasp_assist", "pose_estimation"):
        if key in task and not isinstance(task[key], dict):
            raise ValueError(f"{path}: {key} must be a mapping")
    return task


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def _stereo_settings(settings: dict, source: Path) -> dict:
    """Read the same algorithm settings as preprocessing. Only asset paths vary by host."""
    if not isinstance(settings, dict) or "config_path" not in settings:
        raise ValueError("perception.stereo.config_path must reference StereoDepth.yaml")
    unknown = settings.keys() - {"config_path", "repo_path", "ckpt_path"}
    if unknown:
        raise ValueError(f"Move stereo algorithm settings to StereoDepth.yaml: {sorted(unknown)}")
    path = _resolve_path(settings["config_path"], source)
    cfg = _read_yaml(path)
    backend = cfg.get("backend")
    if backend not in ("foundation_stereo", "sgbm") or not isinstance(cfg.get(backend), dict):
        raise ValueError(f"{path}: expected a configured foundation_stereo or sgbm backend")
    if cfg.get("fallback_to_sgbm", False) is not False:
        raise ValueError(f"{path}: inference requires fallback_to_sgbm: false")
    lo, hi = cfg.get("min_depth_m"), cfg.get("max_depth_m")
    if not (_is_finite_number(lo) and _is_finite_number(hi) and 0 < lo < hi <= 65.535):
        raise ValueError(f"{path}: invalid stereo min_depth_m or max_depth_m")
    if backend == "foundation_stereo":
        model = cfg[backend]
        for key, env in (("repo_path", "FOUNDATION_STEREO_REPO"), ("ckpt_path", "FOUNDATION_STEREO_CKPT")):
            if settings.get(key):
                model[key] = str(_resolve_path(settings[key], source))
            elif model.get(key):
                model[key] = str(_resolve_path(model[key], path))
            elif os.environ.get(env):
                model[key] = str(Path(os.environ[env]).expanduser().resolve())
    return cfg | {"config_path": str(path)}


def _grasp_assist_settings(settings: Any, prompts: dict[str, str]) -> dict[str, Any]:
    section = "deployment.grasp_assist"
    if not isinstance(settings, dict):
        raise ValueError(f"{section} must be a mapping")
    arms = settings.get("arms", {})
    if not isinstance(arms, dict) or arms.keys() - {"right", "left"}:
        raise ValueError(f"{section}.arms must be a mapping of right/left overrides")
    base = _validate_grasp_assist(
        {key: value for key, value in settings.items() if key != "arms"},
        prompts,
        section,
    )
    overrides = {}
    for side in ("right", "left"):
        values = arms.get(side, {})
        side_section = f"{section}.arms.{side}"
        if not isinstance(values, dict):
            raise ValueError(f"{side_section} must be a mapping")
        validated = _validate_grasp_assist(base | values, prompts, side_section)
        overrides[side] = {key: validated[key] for key in values}
    return base | {"arms": overrides}


def grasp_assist_for_side(settings: dict[str, Any], side: str) -> dict[str, Any]:
    """Resolve the base grasp assist settings and the given side's overrides."""
    overrides = settings.get("arms", {}).get(side, {})
    return {key: value for key, value in settings.items() if key != "arms"} | overrides


def _validate_grasp_assist(settings, prompts, section):
    defaults = {
        "enabled": False,
        "estimate_volume_center": True,
        "target_object_key": None,
        "grasp_threshold": 0.65,
        "trigger_distance_m": 0.15,
        "position_gain": 0.8,
        "max_correction_m": 0.08,
        "min_approach_steps": 8,
        "max_approach_step_m": 0.008,
        "hold_steps": 6,
    }
    unknown = settings.keys() - defaults.keys()
    if unknown:
        unknown_names = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"{section} has unknown settings: {unknown_names}")
    settings = defaults | settings
    for name in ("enabled", "estimate_volume_center"):
        if type(settings[name]) is not bool:
            raise ValueError(f"{section}.{name} must be a boolean")
    key = settings["target_object_key"]
    if key is not None and (not isinstance(key, str) or key not in prompts):
        raise ValueError(
            f"{section}.target_object_key must be null or name an object prompt"
        )
    threshold = settings["grasp_threshold"]
    if type(threshold) is not float or not 0 < threshold < 1:
        raise ValueError(f"{section}.grasp_threshold must be a float in (0, 1)")
    for name in (
        "trigger_distance_m",
        "position_gain",
        "max_correction_m",
        "max_approach_step_m",
    ):
        value = settings[name]
        if not _is_finite_number(value):
            raise ValueError(f"{section}.{name} must be a finite number")
        settings[name] = float(value)
    if settings["trigger_distance_m"] <= 0:
        raise ValueError(f"{section}.trigger_distance_m must be positive")
    if not 0 <= settings["position_gain"] <= 1:
        raise ValueError(f"{section}.position_gain must be in [0, 1]")
    if settings["max_correction_m"] < 0:
        raise ValueError(f"{section}.max_correction_m must be non-negative")
    if settings["max_approach_step_m"] <= 0:
        raise ValueError(f"{section}.max_approach_step_m must be positive")
    for name in ("min_approach_steps", "hold_steps"):
        value = settings[name]
        if type(value) is not int or value < 0:
            raise ValueError(f"{section}.{name} must be a non-negative integer")
    return settings


def _rtc_settings(settings: Any) -> dict[str, Any]:
    section = "deployment.rtc"
    if not isinstance(settings, dict):
        raise ValueError(f"{section} must be a mapping")
    defaults = {
        "enabled": False,
        "mode": "guided",
        "prefix_attention_schedule": "exp",
        "max_guidance_weight": 5.0,
        "execution_horizon": 15,
    }
    unknown = settings.keys() - defaults.keys()
    if unknown:
        unknown_names = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"{section} has unknown settings: {unknown_names}")
    merged = defaults | settings
    if type(merged["enabled"]) is not bool:
        raise ValueError(f"{section}.enabled must be a boolean")
    mode = merged["mode"]
    if not isinstance(mode, str) or mode not in ("guided", "trained"):
        raise ValueError(f"{section}.mode must be 'guided' or 'trained'")
    schedule = merged["prefix_attention_schedule"]
    if not isinstance(schedule, str) or schedule.strip().lower() not in (
        "zeros",
        "ones",
        "linear",
        "exp",
    ):
        raise ValueError(
            f"{section}.prefix_attention_schedule must be zeros, ones, linear or exp"
        )
    merged["prefix_attention_schedule"] = schedule.strip().lower()
    weight = merged["max_guidance_weight"]
    if not _is_finite_number(weight) or weight <= 0:
        raise ValueError(f"{section}.max_guidance_weight must be a positive number")
    merged["max_guidance_weight"] = float(weight)
    horizon = merged["execution_horizon"]
    if type(horizon) is not int or not 1 <= horizon < 50:
        raise ValueError(
            f"{section}.execution_horizon must be an integer in [1, 50)"
        )
    return merged


def _validate_pose_settings(
    perception: dict[str, Any], prompts: dict[str, str]
) -> None:
    from utils.pose_estimators import list_pose_methods

    available = set(list_pose_methods())
    pose_method = perception.get("pose_method", "support_plane_dense")
    if isinstance(pose_method, str):
        normalized = pose_method.strip().lower()
        if normalized not in available:
            raise ValueError(
                f"perception.pose_method {pose_method!r} is unknown; "
                f"available: {', '.join(sorted(available))}"
            )
        perception["pose_method"] = normalized
    elif isinstance(pose_method, dict) and pose_method:
        valid_keys = set(prompts) | {"default"}
        unknown_keys = set(pose_method) - valid_keys
        if unknown_keys:
            raise ValueError(
                "perception.pose_method has unknown object keys: "
                + ", ".join(sorted(map(str, unknown_keys)))
            )
        normalized_map = {}
        for key, value in pose_method.items():
            if not isinstance(value, str) or value.strip().lower() not in available:
                raise ValueError(
                    f"perception.pose_method.{key} {value!r} is unknown; "
                    f"available: {', '.join(sorted(available))}"
                )
            normalized_map[key] = value.strip().lower()
        perception["pose_method"] = normalized_map
    else:
        raise ValueError(
            "perception.pose_method must be a method name or a non-empty per-object mapping"
        )

    defaults = {
        "inplane_heading_mode": "obb",
        "pca_aniso_thresh": 0.15,
        "obb_aniso_thresh": 0.12,
        "context_normal_axis": "y",
        "use_volumetric_center": False,
        "dense_cloud_max_points": 4000,
    }
    pose_est = perception.get("pose_estimation", {})
    if not isinstance(pose_est, dict):
        raise ValueError("perception.pose_estimation must be a mapping")
    unknown_est = pose_est.keys() - defaults.keys()
    if unknown_est:
        raise ValueError(
            "perception.pose_estimation has unknown settings: "
            + ", ".join(sorted(map(str, unknown_est)))
        )
    merged = defaults | pose_est
    mode = merged["inplane_heading_mode"]
    if not isinstance(mode, str) or mode.strip().lower() not in ("obb", "pca"):
        raise ValueError("perception.pose_estimation.inplane_heading_mode must be 'obb' or 'pca'")
    merged["inplane_heading_mode"] = mode.strip().lower()
    axis = merged["context_normal_axis"]
    if not isinstance(axis, str) or axis.strip().lower() not in ("y", "z"):
        raise ValueError("perception.pose_estimation.context_normal_axis must be 'y' or 'z'")
    merged["context_normal_axis"] = axis.strip().lower()
    for name in ("pca_aniso_thresh", "obb_aniso_thresh"):
        val = merged[name]
        if not _is_finite_number(val) or not 0 <= val < 1:
            raise ValueError(f"perception.pose_estimation.{name} must be in [0, 1)")
        merged[name] = float(val)
    if type(merged["use_volumetric_center"]) is not bool:
        raise ValueError("perception.pose_estimation.use_volumetric_center must be a boolean")
    max_pts = merged["dense_cloud_max_points"]
    if type(max_pts) is not int or max_pts < 16:
        raise ValueError("perception.pose_estimation.dense_cloud_max_points must be an integer >= 16")
    perception["pose_estimation"] = merged


def load_config(
    path: str | Path, *, task: str | None = None, arm_mode: str | None = None
) -> InferenceConfig:
    """Load params and an optional task, resolving paths from the defining YAML.

    Null calibration values are allowed for inspection. Call
    validate_runtime_config before constructing any inference models.
    """
    source = Path(path).expanduser().resolve()
    values = _read_yaml(source)
    groups = ("policy", "camera", "perception", "deployment")
    for name in groups:
        if not isinstance(values.get(name), dict):
            raise ValueError(f"{source}: {name} must be a mapping")

    policy = dict(values["policy"])
    camera = dict(values["camera"])
    perception = dict(values["perception"])
    deployment = dict(values["deployment"])
    if "placement_clearance" in deployment:
        raise ValueError("deployment.placement_clearance has been removed")
    mode = arm_mode if arm_mode is not None else deployment.get("arm_mode", "single_right")
    if not isinstance(mode, str) or mode not in ARM_SIDES:
        raise ValueError("deployment.arm_mode must be single_right, single_left or bimanual")
    deployment["arm_mode"] = mode
    ckpt_source = source
    noise_path_source = source
    task_name = task if task is not None else values.get("task")
    task_source = None
    if task_name is not None:
        if not isinstance(task_name, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", task_name
        ):
            raise ValueError(
                f"{source}: invalid task name {task_name!r}. "
                "Use letters, digits, '_' or '-'."
            )
        tasks_dir = _resolve_path(values.get("tasks_dir", "tasks"), source)
        task_source = (tasks_dir / f"{task_name}.yaml").resolve()
        task_cfg = _read_task(task_source, task_name)

        policy["ckpt"] = task_cfg["ckpt"]
        ckpt_source = task_source
        perception["anchor_key"] = task_cfg["anchor_key"]
        perception["object_prompts"] = dict(task_cfg["object_prompts"])
        for key in (
            "split_key",
            "shared_context",
            "split_x_ratio",
            "pose_method",
            "object_update_mode",
        ):
            if key in task_cfg:
                perception[key] = task_cfg[key]
        if "pose_estimation" in task_cfg:
            base_pose_est = perception.get("pose_estimation", {})
            if not isinstance(base_pose_est, dict):
                raise ValueError("perception.pose_estimation must be a mapping")
            perception["pose_estimation"] = base_pose_est | task_cfg["pose_estimation"]
        if "noise_seed" in task_cfg:
            policy["noise_seed"] = task_cfg["noise_seed"]
        if "noise_path" in task_cfg:
            policy["noise_path"] = task_cfg["noise_path"]
            noise_path_source = task_source
        if "object_colors" in task_cfg:
            rendering = perception.get("rendering", {})
            if not isinstance(rendering, dict):
                raise ValueError("perception.rendering must be a mapping")
            base_colors = rendering.get("object_colors", {})
            if not isinstance(base_colors, dict):
                raise ValueError("perception.rendering.object_colors must be a mapping")
            perception["rendering"] = rendering | {
                "object_colors": base_colors | task_cfg["object_colors"]
            }
        if "grasp_assist" in task_cfg:
            grasp_assist = deployment.get("grasp_assist", {})
            if not isinstance(grasp_assist, dict):
                raise ValueError("deployment.grasp_assist must be a mapping")
            merged = grasp_assist | task_cfg["grasp_assist"]
            base_arms = grasp_assist.get("arms")
            task_arms = task_cfg["grasp_assist"].get("arms")
            if isinstance(base_arms, dict) and isinstance(task_arms, dict):
                merged["arms"] = {
                    side: (
                        (base_arms.get(side) if isinstance(base_arms.get(side), dict) else {})
                        | (task_arms.get(side) if isinstance(task_arms.get(side), dict) else {})
                    )
                    for side in ("right", "left")
                    if side in base_arms or side in task_arms
                } | {
                    key: value
                    for key, value in task_arms.items()
                    if key not in ("right", "left")
                }
            deployment["grasp_assist"] = merged

    policy["ckpt"] = str(_resolve_path(policy.get("ckpt"), ckpt_source))
    policy.setdefault("noise_seed", 0)
    if type(policy["noise_seed"]) is not int or not 0 <= policy["noise_seed"] < 2**64:
        raise ValueError("policy.noise_seed must be an integer in [0, 2**64)")
    if policy.get("noise_path") is not None:
        policy["noise_path"] = str(
            _resolve_path(policy["noise_path"], noise_path_source)
        )
    steps = policy.get("num_inference_steps")
    if type(steps) is not int or steps <= 0:
        raise ValueError(
            f"{source}: policy.num_inference_steps must be a positive integer"
        )
    for name in ("ode_cache", "cuda_graph"):
        policy.setdefault(name, True)
        if type(policy[name]) is not bool:
            raise ValueError(f"policy.{name} must be a boolean")
    if policy["cuda_graph"] and not policy["ode_cache"]:
        raise ValueError("policy.cuda_graph requires policy.ode_cache")
    if camera.get("image_size_hw") != [480, 640]:
        raise ValueError(f"{source}: camera.image_size_hw must be [480, 640]")

    for name in ("intrinsics_path", "extrinsics_path"):
        camera[name] = str(_resolve_path(camera.get(name), source))
    intrinsics = _read_yaml(Path(camera["intrinsics_path"]))
    if intrinsics.get("image_size_hw") != camera["image_size_hw"]:
        raise ValueError(
            "intrinsics.image_size_hw differs from the transmitted image size"
        )
    if intrinsics.get("rectified") is not True:
        raise ValueError("intrinsics.rectified must be true for the serving contract")
    for side in ("left", "right"):
        if not isinstance(intrinsics.get(side), dict):
            raise ValueError(f"intrinsics.{side} must be a mapping with K")

    erase_arms = perception.setdefault("erase_arms", True)
    if type(erase_arms) is not bool:
        raise ValueError("perception.erase_arms must be a boolean")
    prompts = perception.get("object_prompts")
    reserved_names = {"arms", "hand", "self", "name", "file", "allow_pickle"}
    if not isinstance(prompts, dict) or not prompts or any(
        not isinstance(key, str)
        or re.fullmatch(r"[A-Za-z0-9_-]+", key) is None
        or key in reserved_names
        or not isinstance(prompt, str)
        or not prompt.strip()
        for key, prompt in prompts.items()
    ):
        raise ValueError(
            "perception.object_prompts must map object names (letters, digits, '_' or '-') "
            f"to nonempty prompts; reserved names: {', '.join(sorted(reserved_names))}"
        )
    anchor_key = perception.setdefault("anchor_key", "obj1")
    if not isinstance(anchor_key, str) or anchor_key not in prompts:
        raise ValueError("perception.anchor_key must name an entry in object_prompts")
    split_key = perception.setdefault("split_key", None)
    if split_key is not None and (not isinstance(split_key, str) or split_key not in prompts):
        raise ValueError("perception.split_key must be null or name an object prompt")
    if mode == "bimanual" and split_key is None:
        raise ValueError("perception.split_key must name an object prompt in bimanual mode")
    for key, default in (("shared_context", True), ("split_single_arm", False)):
        if type(perception.setdefault(key, default)) is not bool:
            raise ValueError(f"perception.{key} must be a boolean")
    ratio = perception.setdefault("split_x_ratio", 0.5)
    if not _is_finite_number(ratio) or not 0 < ratio < 1:
        raise ValueError("perception.split_x_ratio must be a number in (0, 1)")
    perception["split_x_ratio"] = float(ratio)
    if perception.get("object_update_mode", "continuous") not in (
        "continuous",
        "events",
        "kinematic",
    ):
        raise ValueError(
            "perception.object_update_mode must be continuous, events or kinematic"
        )
    perception["stereo"] = _stereo_settings(perception.get("stereo"), source)
    _validate_pose_settings(perception, prompts)
    for key in ("dino_precision", "sam_precision"):
        if perception.get("segmentation", {}).get(key, "float32") not in (
            "float32",
            "float16",
            "bfloat16",
        ):
            raise ValueError(f"segmentation.{key} must be float32, float16 or bfloat16")
    segmentation = perception.get("segmentation", {})
    revision = segmentation.get("dino_cuda_kernel_revision")
    if revision is not None and (
        not isinstance(revision, str)
        or len(revision) != 40
        or any(character not in "0123456789abcdef" for character in revision)
    ):
        raise ValueError(
            "segmentation.dino_cuda_kernel_revision must be a pinned 40-character commit"
        )
    for key in ("dino_shortest_edge",):
        size = segmentation.get(key, 800)
        if type(size) is not int or not 32 <= size <= 1333:
            raise ValueError(f"segmentation.{key} must be an integer in [32, 1333]")
    for group, keys in (
        ("segmentation", ("joint_object_detection",)),
        ("lama", ("static_batch", "cuda_graph")),
    ):
        for key in keys:
            if type(perception.get(group, {}).get(key, False)) is not bool:
                raise ValueError(f"{group}.{key} must be a boolean")

    deployment["log_dir"] = str(
        _resolve_path(deployment.get("log_dir", "runs/inference"), source)
    )
    if deployment.get("diagnostic_mode", "canvas") not in ("canvas", "full"):
        raise ValueError("deployment.diagnostic_mode must be canvas or full")
    if deployment.get("diagnostic_dir") is not None:
        deployment["diagnostic_dir"] = str(
            _resolve_path(deployment["diagnostic_dir"], source)
        )
    smoothing = deployment.get("trajectory_smoothing", {})
    if not isinstance(smoothing, dict):
        raise ValueError("deployment.trajectory_smoothing must be a mapping")
    smoothing_defaults = {"enabled": False, "alpha_pos": 0.5, "alpha_rot": 0.5}
    if smoothing.keys() - smoothing_defaults.keys():
        raise ValueError("deployment.trajectory_smoothing has unknown settings")
    smoothing = smoothing_defaults | smoothing
    if type(smoothing["enabled"]) is not bool:
        raise ValueError("deployment.trajectory_smoothing.enabled must be a boolean")
    for name in ("alpha_pos", "alpha_rot"):
        alpha = smoothing[name]
        if type(alpha) not in (int, float) or not 0 <= alpha < 1:
            raise ValueError(f"deployment.trajectory_smoothing.{name} must be in [0, 1)")
        smoothing[name] = float(alpha)
    deployment["trajectory_smoothing"] = smoothing
    deployment["rtc"] = _rtc_settings(deployment.get("rtc", {}))
    deployment["grasp_assist"] = _grasp_assist_settings(
        deployment.get("grasp_assist", {}), prompts
    )

    return InferenceConfig(
        source=source,
        policy=policy,
        camera=camera,
        perception=perception,
        deployment=deployment,
        intrinsics=intrinsics,
        extrinsics=_read_yaml(Path(camera["extrinsics_path"])),
        task=task_name,
        task_source=task_source,
    )


def validate_runtime_config(config: InferenceConfig) -> None:
    """Reject absent/invalid metric calibration and missing checkpoint sidecars.

    This checks configuration readiness only; it does not load or validate a
    policy, initialize perception, or certify a physical calibration.
    """
    matrices = {
        "intrinsics.left.K": config.intrinsics.get("left", {}).get("K"),
        "intrinsics.right.K": config.intrinsics.get("right", {}).get("K"),
        "extrinsics.T_left_from_right": config.extrinsics.get("T_left_from_right"),
        "extrinsics.T_EE_from_hand": config.extrinsics.get("T_EE_from_hand"),
    }
    missing = [name for name, value in matrices.items() if value is None]
    if missing:
        raise ValueError("Missing calibration: " + ", ".join(missing))
    if config.extrinsics.get("translation_unit") != "m":
        raise ValueError("extrinsics.translation_unit must be 'm'")
    for name, value in matrices.items():
        try:
            matrix = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric matrix values") from exc
        shape = (3, 3) if name.endswith(".K") else (4, 4)
        if matrix.shape != shape or not np.isfinite(matrix).all():
            raise ValueError(f"{name} must be a finite {shape} matrix")
        if shape == (3, 3):
            if (
                matrix[0, 0] <= 0
                or matrix[1, 1] <= 0
                or not np.allclose(matrix[2], [0, 0, 1])
            ):
                raise ValueError(
                    f"{name} must contain positive focal lengths and row [0, 0, 1]"
                )
        elif (
            not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5)
        ):
            raise ValueError(f"{name} must be a rigid transform")
    if np.linalg.norm(np.asarray(matrices["extrinsics.T_left_from_right"])[:3, 3]) == 0:
        raise ValueError(
            "extrinsics.T_left_from_right must have a nonzero stereo baseline"
        )

    left = np.asarray(matrices["intrinsics.left.K"])
    right = np.asarray(matrices["intrinsics.right.K"])
    T = np.asarray(matrices["extrinsics.T_left_from_right"])
    if not np.allclose(left, right, atol=1e-5) or not np.allclose(
        left[[0, 1], [1, 0]], 0, atol=1e-8
    ):
        raise ValueError("Rectified stereo requires matching zero-skew intrinsics")
    if (
        not np.allclose(T[:3, :3], np.eye(3), atol=1e-5)
        or T[0, 3] <= 0
        or not np.allclose(T[1:3, 3], 0, atol=1e-6)
    ):
        raise ValueError(
            "Rectified baseline must point along positive left optical X in metres"
        )
    if config.policy["num_inference_steps"] != 20:
        raise ValueError("The approved baseline requires 20 ODE steps")
    if (
        config.deployment.get("mode") != "chunk"
        or config.deployment.get("action_fps") != 30
    ):
        raise ValueError("HumanEgo deployment requires chunk mode at 30 Hz")
    rtc = config.deployment.get("rtc", {})
    if rtc.get("enabled", False) and rtc.get("mode") == "trained":
        raise ValueError("deployment.rtc.mode='trained' is not yet implemented for HumanEgo")

    for file in policy_files(config).values():
        if not file.is_file():
            raise FileNotFoundError(f"Required inference file is missing: {file}")


def policy_files(config: InferenceConfig) -> dict[str, Path]:
    checkpoint = Path(config.policy["ckpt"])
    files = {
        "checkpoint": checkpoint,
        "training_config": checkpoint.parent / "config.json",
        "dataset_stats": checkpoint.parent / "dataset_stats.json",
    }
    if config.policy.get("noise_path") is not None:
        files["noise"] = Path(config.policy["noise_path"])
    stereo = config.perception["stereo"]
    files["stereo_config"] = Path(stereo["config_path"])
    if stereo["backend"] == "foundation_stereo":
        model = stereo["foundation_stereo"]
        if not model.get("ckpt_path"):
            raise ValueError("Set perception.stereo.ckpt_path or FOUNDATION_STEREO_CKPT")
        files["stereo_checkpoint"] = Path(model["ckpt_path"])
        files["stereo_model_config"] = files["stereo_checkpoint"].with_name("cfg.yaml")
        if model.get("repo_path"):
            files["stereo_source"] = Path(model["repo_path"]) / "core/foundation_stereo.py"
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", required=True, type=Path)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--arm_mode", choices=tuple(ARM_SIDES))
    parser.add_argument("--validate-runtime", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config_path, task=args.task, arm_mode=args.arm_mode)
    if args.validate_runtime:
        validate_runtime_config(config)
    print(f"Configuration loaded: {config.source}")
    if config.task is not None:
        print(f"Task: {config.task}")
        print(f"Task config: {config.task_source}")
    print(f"Checkpoint: {config.policy['ckpt']}")
    print(f"Stereo backend: {config.perception['stereo']['backend']}")
    print("Stereo images: RGB uint8, each 640x480")


if __name__ == "__main__":
    main()
