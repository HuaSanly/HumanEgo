"""Native serving adapter; all neural inference remains in the original ICTPolicy."""

import logging
import math
import time
from fractions import Fraction

import numpy as np
import torch
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.inference import ChunkPolicySpec, ExecutionMode
from scipy.spatial.transform import Rotation, Slerp

from .config import (
    ARM_SIDES,
    InferenceConfig,
    _is_finite_number,
    grasp_assist_for_side,
    placement_clearance_for_side,
)
from .configuration_humanego import HumanEgoConfig
from .data_types import PreparedObservation
from .diagnostics import current_trace
from .perception import mirror_pose
from .policy import ICTPolicy
from .runtime_logging import record_done_probability, request_tag

logger = logging.getLogger(__name__)


def _smoothstep(u):
    # A chunk can run past the ramp when its remaining steps cannot fit the hold.
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _object_grasp_center_cam(obj, estimate_volume_center):
    origin = np.asarray(obj.T_in_cam[:3, 3], dtype=np.float64)
    center_local = getattr(obj, "grasp_center_local", None)
    if estimate_volume_center and center_local is not None:
        center_local = np.asarray(center_local, dtype=np.float64)
        if center_local.shape == (3,):
            rotation = np.asarray(obj.T_in_cam[:3, :3], dtype=np.float64)
            pos = rotation @ center_local + origin
            if np.isfinite(pos).all():
                return pos, True
    return origin, False


def _assist_grasp_poses(poses, grasp, scene, T_align, settings):
    """Guide the first predicted closure toward an object in the camera frame."""
    if not (
        settings.get("enabled", False) is True
        and scene.gripper <= 0.5
        and scene.latched_object is None
        and scene.objects
    ):
        return poses, grasp, None
    close_steps = np.flatnonzero(
        np.asarray(grasp).reshape(-1) >= settings["grasp_threshold"]
    )
    if not close_steps.size or close_steps[0] >= len(poses):
        return poses, grasp, None
    close_idx = int(close_steps[0])
    close_pose = poses[close_idx]
    close_pos = np.asarray(close_pose[:3, 3], dtype=np.float64)

    target_key = settings["target_object_key"]
    estimate_volume_center = settings.get("estimate_volume_center", True)
    if target_key is None:
        target_key = min(
            scene.objects,
            key=lambda key: np.linalg.norm(
                _object_grasp_center_cam(scene.objects[key], estimate_volume_center)[0]
                - close_pos
            ),
        )
    obj = scene.objects.get(target_key)
    if obj is None:
        return poses, grasp, None

    # The 6D decoder can produce a degenerate basis for a malformed prediction.
    rotations = poses[:, :3, :3]
    if (
        not np.isfinite(rotations).all()
        or not np.allclose(rotations.swapaxes(1, 2) @ rotations, np.eye(3), atol=1e-4)
        or not np.allclose(np.linalg.det(rotations), 1.0, atol=1e-4)
    ):
        return poses, grasp, None

    obj_center_cam, volume_center_used = _object_grasp_center_cam(
        obj, estimate_volume_center
    )
    target_hand_pos = obj_center_cam + np.asarray(
        settings["target_offset_cam_m"], dtype=np.float64
    )
    T_align = np.asarray(T_align, dtype=np.float64)
    target_hand = close_pose @ T_align
    target_hand[:3, 3] = target_hand_pos
    target_ee_pos = (target_hand @ np.linalg.inv(T_align))[:3, 3]
    delta = target_ee_pos - close_pos
    dist_m = float(np.linalg.norm(delta))
    if not np.isfinite(dist_m) or dist_m > settings["trigger_distance_m"]:
        return poses, grasp, None
    correction = settings["position_gain"] * delta
    corr_norm = float(np.linalg.norm(correction))
    max_correction = settings["max_correction_m"]
    if corr_norm > max_correction:
        correction *= max_correction / corr_norm
        corr_norm = float(np.linalg.norm(correction))

    min_ramp_steps = settings["approach_ramp_steps"]
    max_step = settings.get("max_approach_step_m")
    required_ramp_steps = min_ramp_steps
    if max_step is not None and max_step > 0 and corr_norm > 0:
        peak_step = 1.5 * corr_norm
        step_count = peak_step / max_step
        # A positive finite limit can still make the float ratio overflow.
        speed_steps = (
            math.ceil(step_count)
            if math.isfinite(step_count)
            else math.ceil(Fraction(peak_step) / Fraction(max_step))
        )
        required_ramp_steps = max(min_ramp_steps, speed_steps)

    horizon = len(poses)
    hold_steps = settings["hold_steps"]
    delay_close_for_ramp = settings.get("delay_close_for_ramp", True)
    if horizon == 1:
        ramp_start = 0
        effective_close_idx = 0
    else:
        ramp_from_chunk_start = settings.get("ramp_from_chunk_start", True)
        ramp_start = (
            0 if ramp_from_chunk_start else max(0, close_idx - required_ramp_steps)
        )
        available_steps = close_idx - ramp_start
        if available_steps >= required_ramp_steps or not delay_close_for_ramp:
            effective_close_idx = close_idx
        else:
            min_tail = min(max(1, min(hold_steps, 4)), horizon)
            max_close_idx = max(close_idx, horizon - min_tail)
            desired_close_idx = ramp_start + required_ramp_steps
            effective_close_idx = (
                desired_close_idx if desired_close_idx <= max_close_idx else None
            )
    reached_target = effective_close_idx is not None

    shift = (effective_close_idx - close_idx) if reached_target else 0
    base_poses = poses
    if not reached_target:
        base_poses = poses.copy()
        base_poses[close_idx + 1 :] = close_pose
    elif shift > 0:
        base_poses = poses.copy()
        base_poses[close_idx + 1 : effective_close_idx + 1] = close_pose
        tail_len = horizon - (effective_close_idx + 1)
        if tail_len > 0:
            base_poses[effective_close_idx + 1 :] = poses[
                close_idx + 1 : close_idx + 1 + tail_len
            ]

    assisted = base_poses.copy()
    base_rotations = base_poses[:, :3, :3]
    if not reached_target:
        ramp_len = horizon - ramp_start
        # The reciprocal also works when the step count exceeds the float range.
        progress = np.arange(ramp_len, dtype=np.float64) * (1 / required_ramp_steps)
        weights = _smoothstep(progress)
        assisted[ramp_start:, :3, 3] += weights[:, None] * correction
        max_added_step_m = (
            float(np.max(np.diff(weights)) * corr_norm) if ramp_len > 1 else 0.0
        )
    else:
        if ramp_start < effective_close_idx:
            span = effective_close_idx - ramp_start
            if (
                not delay_close_for_ramp
                and ramp_start == 0
                and effective_close_idx < required_ramp_steps
            ):
                progress = np.arange(1, span + 1, dtype=np.float64) / (span + 1)
            else:
                progress = np.arange(span, dtype=np.float64) / span
            weights = _smoothstep(progress)
            assisted[ramp_start:effective_close_idx, :3, 3] += (
                weights[:, None] * correction
            )
            full_weights = np.append(weights, 1.0)
            max_added_step_m = float(np.max(np.diff(full_weights)) * corr_norm)
        else:
            max_added_step_m = corr_norm

        hold_end = min(horizon, effective_close_idx + max(1, hold_steps))
        assisted[effective_close_idx:hold_end, :3, 3] = close_pos + correction
        if hold_steps:
            assisted[effective_close_idx:hold_end, :3, :3] = close_pose[:3, :3]

        release_steps = settings["release_ramp_steps"]
        release_count = min(release_steps, horizon - hold_end)
        if release_count:
            last_hold = hold_end - 1
            release = slice(hold_end, hold_end + release_count)
            progress = np.array(
                [offset / (release_steps + 1) for offset in range(1, release_count + 1)]
            )
            weights = (1.0 - _smoothstep(progress))[:, None]
            pos_residual = assisted[last_hold, :3, 3] - base_poses[last_hold, :3, 3]
            assisted[release, :3, 3] += weights * pos_residual
            if hold_steps:
                rot_residual = base_rotations[last_hold].T @ assisted[last_hold, :3, :3]
                rotvec = Rotation.from_matrix(rot_residual).as_rotvec()
                assisted[release, :3, :3] = base_rotations[release] @ Rotation.from_rotvec(
                    weights * rotvec
                ).as_matrix()

    assisted_grasp = grasp
    grasp_delayed = not reached_target or shift > 0
    if grasp_delayed:
        grasp_arr = np.asarray(grasp)
        grasp_flat = grasp_arr.reshape(-1).astype(np.float64, copy=True)
        pre_val = float(grasp_flat[close_idx - 1]) if close_idx > 0 else 0.0
        suppressed = max(0.0, min(pre_val, settings["grasp_threshold"] - 0.05))
        if not reached_target:
            grasp_flat[close_idx:] = np.minimum(grasp_flat[close_idx:], suppressed)
        else:
            shifted = grasp_flat.copy()
            shifted[close_idx:effective_close_idx] = suppressed
            shifted[effective_close_idx:] = grasp_flat[close_idx : horizon - shift]
            grasp_flat = shifted
        dtype = np.float64
        if isinstance(grasp, np.ndarray) and np.issubdtype(grasp.dtype, np.floating):
            dtype = grasp.dtype
        assisted_grasp = grasp_flat.reshape(grasp_arr.shape).astype(dtype, copy=False)

    return assisted, assisted_grasp, {
        "target_object_key": target_key,
        "close_idx": close_idx,
        "effective_close_idx": effective_close_idx,
        "ramp_start": ramp_start,
        "ramp_steps": (
            effective_close_idx - ramp_start if reached_target else horizon - ramp_start
        ),
        "required_ramp_steps": required_ramp_steps,
        "reached_target": reached_target,
        "grasp_delayed": grasp_delayed,
        "max_added_step_m": max_added_step_m,
        "dist_m": dist_m,
        "correction_cam_m": correction.tolist(),
        "volume_center_used": volume_center_used,
        "target_hand_pos_cam_m": target_hand_pos.tolist(),
        "volume_center_info": getattr(obj, "grasp_center_info", None)
        if volume_center_used
        else None,
    }


def _guard_placement_clearance(poses, scene, T_align, settings):
    """Lift the hand over the placement target along its support-plane normal."""
    if not (
        settings.get("enabled", False) is True
        and scene.latched_object is not None
        and (not settings.get("require_closed_gripper", True) or scene.gripper > 0.5)
        and scene.objects
    ):
        return poses, None

    target_key = settings["target_object_key"] or scene.model_anchor_key
    if target_key == scene.latched_object:
        return poses, None
    obj = scene.objects.get(target_key)
    info = getattr(obj, "grasp_center_info", None)
    if not isinstance(info, dict):
        return poses, None
    h_top_m = info.get("h_top_m")
    intercept = info.get("support_intercept_m")
    if not (_is_finite_number(h_top_m) and h_top_m > 0 and _is_finite_number(intercept)):
        return poses, None
    try:
        normal = np.asarray(info.get("support_normal_cam"))
    except (TypeError, ValueError):
        return poses, None
    if normal.shape != (3,) or normal.dtype.kind not in "fiu" or not np.isfinite(normal).all():
        return poses, None
    normal = normal.astype(np.float64, copy=False)
    normal_length = np.linalg.norm(normal)
    if not 0.99 <= normal_length <= 1.01:
        return poses, None
    normal = normal / normal_length

    obj_center_cam = np.asarray(obj.T_in_cam[:3, 3], dtype=np.float64)
    T_align = np.asarray(T_align, dtype=np.float64)
    if not (
        settings["max_lift_m"] > 0
        and len(poses)
        and np.isfinite(poses).all()
        and np.isfinite(obj_center_cam).all()
        and T_align.shape == (4, 4)
        and np.isfinite(T_align).all()
    ):
        return poses, None

    min_surface_height_m = max(
        float(h_top_m) + settings["clearance_above_top_m"], settings["min_height_m"]
    )
    obj_radius_m = info.get("horiz_radius_m")
    if not (_is_finite_number(obj_radius_m) and obj_radius_m >= 0):
        width_m = info.get("w_min_m")
        obj_radius_m = 0.5 * width_m if _is_finite_number(width_m) and width_m >= 0 else 0.0
    inner_radius_m = obj_radius_m + settings["horizontal_margin_m"]
    blend_m = settings["horizontal_blend_m"]
    outer_radius_m = inner_radius_m + blend_m
    if not (math.isfinite(min_surface_height_m) and math.isfinite(outer_radius_m)):
        return poses, None

    hand_positions = poses[:, :3, :3] @ T_align[:3, 3] + poses[:, :3, 3]
    heights = hand_positions @ normal + intercept
    rel = hand_positions - obj_center_cam
    rel_horiz = rel - (rel @ normal)[:, None] * normal
    horiz_dist = np.linalg.norm(rel_horiz, axis=1)
    if not (np.isfinite(heights).all() and np.isfinite(horiz_dist).all()):
        return poses, None
    if blend_m > 0:
        weights = _smoothstep((outer_radius_m - horiz_dist) / blend_m)
    else:
        weights = (horiz_dist <= inner_radius_m).astype(np.float64)
    deficit = np.maximum(0.0, min_surface_height_m - heights)
    lifts = np.minimum(weights * deficit, settings["max_lift_m"])
    max_lift = float(np.max(lifts))
    if not math.isfinite(max_lift) or max_lift <= 1e-9:
        return poses, None

    guarded = poses.copy()
    guarded[:, :3, 3] = poses[:, :3, 3] + lifts[:, None] * normal
    affected = lifts > 1e-9
    return guarded, {
        "target_object_key": target_key,
        "h_top_m": float(h_top_m),
        "min_surface_height_m": float(min_surface_height_m),
        "obj_horiz_radius_m": float(obj_radius_m),
        "inner_radius_m": float(inner_radius_m),
        "affected_steps": int(np.count_nonzero(affected)),
        "max_lift_m": max_lift,
        "min_input_height_m": float(np.min(heights[affected])),
        "min_guarded_height_m": float(np.min((heights + lifts)[affected])),
    }


def _smooth_ee_poses(poses, measured_ee, *, alpha_pos, alpha_rot):
    """Apply position EMA and rotation Slerp from the measured EE pose."""
    smoothed = poses.copy()
    if alpha_pos:
        previous_position = measured_ee[:3, 3]
        for position in smoothed[:, :3, 3]:
            position[:] = alpha_pos * previous_position + (1 - alpha_pos) * position
            previous_position = position
    if alpha_rot:
        previous_rotation = Rotation.from_matrix(measured_ee[:3, :3])
        targets = Rotation.from_matrix(poses[:, :3, :3])
        for index, target in enumerate(targets):
            keyframes = Rotation.concatenate((previous_rotation, target))
            previous_rotation = Slerp([0.0, 1.0], keyframes)(1 - alpha_rot)
            smoothed[index, :3, :3] = previous_rotation.as_matrix()
    return smoothed


def _pack_actions(poses, grasp):
    return np.concatenate(
        [poses[:, :3, 3], poses[:, :3, :2].reshape(50, 6), grasp.reshape(50, 1)],
        axis=-1,
    ).astype(np.float32, copy=False)


class HumanEgoPolicy(PreTrainedPolicy):
    config_class = HumanEgoConfig
    name = "humanego"

    def __init__(self, config: HumanEgoConfig, serving_config: InferenceConfig):
        super().__init__(config)
        settings = serving_config.policy
        original = ICTPolicy(settings, device=config.device)
        if (
            not original.single_hand
            or original.single_hand_side != "right"
            or original.action_mode != "absolute"
            or original.frame_mode not in ("anchor_frame", "camera_frame")
            or original.pred_horizon != 50
            or original.use_pcd_features
            or original.num_inference_steps != 20
        ):
            raise ValueError(
                "HumanEgo serving requires a single right hand, absolute actions, "
                "anchor_frame or camera_frame, 50 predictions, 20 ODE steps, and no PCD features. "
                f"Checkpoint has single_hand={original.single_hand}, side={original.single_hand_side}, "
                f"action_mode={original.action_mode}, frame_mode={original.frame_mode}, "
                f"pred_horizon={original.pred_horizon}, ode_steps={original.num_inference_steps}, "
                f"use_pcd_features={original.use_pcd_features}."
            )
        noise_path = settings.get("noise_path")
        if noise_path is None:
            generator = torch.Generator(device="cpu").manual_seed(settings["noise_seed"])
            noise = torch.randn(
                original.noise.shape, generator=generator, dtype=torch.float32
            )
        else:
            with open(noise_path, "rb") as stream:
                values = np.load(stream, allow_pickle=False)
            if (
                not isinstance(values, np.ndarray)
                or values.shape != tuple(original.noise.shape)
                or values.dtype.kind != "f"
                or not np.isfinite(values).all()
                or np.abs(values).max() > np.finfo(np.float32).max
            ):
                raise ValueError(
                    f"Invalid fixed noise in {noise_path}: expected finite floating-point "
                    f"values with shape {tuple(original.noise.shape)}"
                )
            noise = torch.from_numpy(values.astype(np.float32, copy=False))
        original.noise.copy_(noise)
        original.device = str(original.noise.device)
        self.policy = original
        self.model = original.model
        self.register_buffer("fixed_noise", original.noise, persistent=False)
        self.T_align = np.asarray(
            serving_config.extrinsics["T_EE_from_hand"], np.float32
        )
        self.arm_mode = serving_config.deployment.get("arm_mode", "single_right")
        self.grasp_assist = serving_config.deployment.get("grasp_assist", {})
        self.placement_clearance = serving_config.deployment.get("placement_clearance", {})
        self.trajectory_smoothing = serving_config.deployment.get(
            "trajectory_smoothing", {}
        )
        self.eval()

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse)
        self.policy._ode_graph_state = None
        self.policy.noise = self.fixed_noise
        self.policy.device = str(self.fixed_noise.device)
        return result

    def chunk_inference_spec(self):
        return ChunkPolicySpec(
            prediction_steps=50,
            execution_steps=self.config.n_action_steps,
            modes=(ExecutionMode.CHUNK,),
            current_observation_only=True,
            retains_session_state=True,
        )

    @torch.inference_mode()
    def predict_action_chunk(self, batch, **kwargs):
        start = time.perf_counter()
        sides = ARM_SIDES[self.arm_mode]
        if isinstance(batch, PreparedObservation):
            prepared = batch
        elif batch.get("observation.humanego.startup_probe") is True:
            # The server discards startup predictions before accepting requests.
            image = np.zeros((240, 320, 3), np.uint8)
            x_rgb = self.policy.prepare_image(image)
            ict, mask = self.policy.build_ict({"right": np.eye(4)}, {"right": 0.0}, {})
            uv = (
                torch.full((1, 2), 0.5, device=self.policy.device)
                if self.policy.use_region_attn
                else None
            )
            prediction, done = self.policy.infer(x_rgb, ict, mask, uv)
            if not 0.0 <= done <= 1.0 or not all(
                np.isfinite(value).all() for value in prediction["right"]
            ):
                raise ValueError("ICTPolicy produced non-finite or invalid startup predictions")
            return torch.zeros(
                (1, 50, 10 * len(sides)), device=self.policy.device, dtype=torch.float32
            )
        else:
            prepared = batch["observation.humanego.prepared"]
        logger.info(
            "policy_started %s active_sides=%s ode_steps=20 prediction_steps=50",
            request_tag(), prepared.active_sides,
        )
        chunks = []
        done_by_side = {}
        for side in sides:
            if side in prepared.active_sides:
                actions, done = self._predict_side(prepared, side)
            else:
                actions, done = np.zeros((50, 10), np.float32), 0.0
            chunks.append(actions)
            done_by_side[side] = done
        done = min((done_by_side[side] for side in prepared.active_sides), default=0.0)
        record_done_probability(done, done_by_side if self.arm_mode == "bimanual" else None)
        actions = np.concatenate(chunks, axis=-1)
        grasp = actions[:, 9::10]
        logger.info(
            "policy_completed %s done=%s inference_s=%.4f grasp_range=[%.5f,%.5f] "
            "first_action=%s last_action=%s done_by_side=%s",
            request_tag(),
            done,
            time.perf_counter() - start,
            float(grasp.min()),
            float(grasp.max()),
            actions[0].astype(np.float64).round(5).tolist(),
            actions[-1].astype(np.float64).round(5).tolist(),
            done_by_side,
        )
        return torch.as_tensor(actions, device=self.policy.device).unsqueeze(0)

    def _predict_side(self, prepared, side):
        scene = prepared.scenes[side]
        image = prepared.clean_bgrs[side]
        # S @ (EE @ alignment) @ S = (S @ EE @ S) @ (S @ alignment @ S).
        alignment = mirror_pose(self.T_align) if side == "left" else self.T_align
        reference = (
            scene.reference_anchor if self.policy.frame_mode == "anchor_frame" else None
        )
        x_rgb = self.policy.prepare_image(image)
        ict, mask = self.policy.build_ict(
            {"right": scene.hand_in_cam},
            {"right": scene.gripper},
            scene.objects,
            anchor_key=scene.model_anchor_key,
            reference_anchor=reference,
        )
        h, w = image.shape[:2]
        uv = self.policy.compute_anchor_uv(
            scene.objects[scene.model_anchor_key], prepared.Ks[side], w, h
        )
        trace = current_trace()
        model_dir = "model" if self.arm_mode == "single_right" else f"model/{side}"
        output_dir = "output" if self.arm_mode == "single_right" else f"output/{side}"
        if trace:
            trace.array(f"{model_dir}/image_rgb_float32.npy", x_rgb)
            pixels = (
                (x_rgb[0].detach().cpu().permute(1, 2, 0).numpy() * 255)
                .round()
                .astype(np.uint8)
            )
            trace.image(f"{model_dir}/image_rgb.png", pixels, rgb=True)
            trace.arrays(
                f"{model_dir}/inputs.npz",
                ict=ict,
                ict_mask=mask,
                anchor_uv=np.array([]) if uv is None else uv,
                fixed_noise=self.policy.noise,
            )
        prediction, done = self.policy.infer(x_rgb, ict, mask, uv)
        pos, rot, grasp = prediction["right"]
        grasp = np.asarray(grasp)
        if trace:
            trace.arrays(
                f"{model_dir}/prediction.npz",
                reference_position_normalized=pos,
                reference_rotation6d=rot,
                grasp=grasp,
                done=done,
            )
        poses = np.stack(
            [
                self.policy.decode_ee_in_cam(p, r, reference, alignment)
                for p, r in zip(pos, rot, strict=True)
            ]
        )
        if (
            poses.shape != (50, 4, 4)
            or grasp.shape not in ((50,), (50, 1))
            or not np.isfinite(poses).all()
            or not np.isfinite(grasp).all()
            or not 0.0 <= done <= 1.0
        ):
            raise ValueError(
                "ICTPolicy produced a non-finite or malformed action chunk"
            )
        if trace:
            trace.array(f"{output_dir}/predicted_ee_actions.npy", _pack_actions(poses, grasp))
        smoothing = self.trajectory_smoothing
        if smoothing.get("enabled", False):
            # Smooth decoded predictions before grasp assist so EMA lag does not
            # pull the assisted close pose away from the target object.
            measured_ee = scene.hand_in_cam @ np.linalg.inv(alignment)
            poses = _smooth_ee_poses(
                poses,
                measured_ee,
                alpha_pos=smoothing["alpha_pos"],
                alpha_rot=smoothing["alpha_rot"],
            )
            if trace:
                trace.array(f"{output_dir}/smoothed_ee_actions.npy", _pack_actions(poses, grasp))
        poses, grasp, assist = _assist_grasp_poses(
            poses, grasp, scene, alignment, grasp_assist_for_side(self.grasp_assist, side)
        )
        if assist is not None:
            ramp_end = assist["effective_close_idx"]
            if ramp_end is None:
                ramp_end = len(poses) - 1
            logger.info(
                "grasp_assist_applied %s side=%s target=%s close_step=%d dist_m=%.4f "
                "correction_cam_m=%s effective_close_step=%s ramp=%d..%s "
                "max_added_step_m=%.4f grasp_delayed=%s",
                request_tag(),
                side,
                assist["target_object_key"],
                assist["close_idx"],
                assist["dist_m"],
                assist["correction_cam_m"],
                assist["effective_close_idx"],
                assist["ramp_start"],
                ramp_end,
                assist["max_added_step_m"],
                assist["grasp_delayed"],
            )
            if trace:
                trace.json(f"{output_dir}/grasp_assist.json", assist)
                trace.array(f"{output_dir}/assisted_ee_actions.npy", _pack_actions(poses, grasp))
        poses, clearance = _guard_placement_clearance(
            poses, scene, alignment, placement_clearance_for_side(self.placement_clearance, side)
        )
        if clearance is not None:
            logger.info(
                "placement_clearance_applied %s side=%s target=%s h_top_m=%.4f "
                "min_height_m=%.4f affected_steps=%d max_lift_m=%.4f",
                request_tag(),
                side,
                clearance["target_object_key"],
                clearance["h_top_m"],
                clearance["min_surface_height_m"],
                clearance["affected_steps"],
                clearance["max_lift_m"],
            )
            if trace:
                trace.json(f"{output_dir}/placement_clearance.json", clearance)
                trace.array(
                    f"{output_dir}/clearance_guarded_ee_actions.npy", _pack_actions(poses, grasp)
                )
        if side == "left":
            poses = mirror_pose(poses)
        actions = _pack_actions(poses, grasp)
        if not np.isfinite(actions).all():
            raise ValueError("ICTPolicy produced a non-finite post-processed action chunk")
        return actions, float(done)

    def select_action(self, batch, **kwargs):
        raise NotImplementedError(
            "Use the official chunk runtime; this adapter has no action queue"
        )

    def forward(self, batch):
        raise NotImplementedError("Use the existing HumanEgo trainer")

    def get_optim_params(self):
        return self.model.parameters()

    def reset(self):
        # Session state belongs to the processor; the model and fixed noise survive.
        pass
