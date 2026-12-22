"""Native serving adapter; all neural inference remains in the original ICTPolicy."""

import logging
import math
import time

import numpy as np
import torch
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.inference import ChunkPolicySpec, ExecutionMode
from scipy.spatial.transform import Rotation, Slerp
from utils.utils_math import o6d_to_rotmat

from .config import ARM_SIDES, InferenceConfig, grasp_assist_for_side
from .configuration_humanego import HumanEgoConfig
from .data_types import PreparedObservation
from .diagnostics import current_trace
from .perception import mirror_pose
from .policy import ICTPolicy
from .runtime_logging import (
    record_done_probability, record_grasp_assisted, request_tag, rtc_request_metadata,
)

logger = logging.getLogger(__name__)


def _smoothstep(u):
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


def _assist_grasp_poses(poses, grasp, scene, T_align, settings, *, rtc_delay: int = 0):
    """Guide the first predicted closure toward an object in the camera frame."""
    if not (
        settings.get("enabled", False) is True
        and scene.gripper <= 0.5
        and scene.latched_object is None
        and scene.objects and len(poses)
    ):
        return poses, grasp, None
    start_idx = min(max(0, int(rtc_delay)), len(poses) - 1)
    close_steps = np.flatnonzero(
        np.asarray(grasp).reshape(-1)[start_idx:] >= settings["grasp_threshold"]
    )
    if not close_steps.size or close_steps[0] + start_idx >= len(poses):
        return poses, grasp, None
    close_idx = int(close_steps[0]) + start_idx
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

    target_hand_pos, volume_center_used = _object_grasp_center_cam(
        obj, estimate_volume_center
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
    corr_applied_norm = float(np.linalg.norm(correction))

    min_approach_steps = int(settings.get("min_approach_steps", 8))
    max_approach_step_m = float(settings.get("max_approach_step_m", 0.008))
    hold_steps = int(settings.get("hold_steps", 6))
    required_ramp_steps = 0
    if (
        min_approach_steps > 0
        and len(poses) - start_idx > 1
        and corr_applied_norm > max_approach_step_m
    ):
        steps_for_corr = int(math.ceil(corr_applied_norm / max_approach_step_m))
        required_ramp_steps = min(len(poses) - 1 - start_idx, max(min_approach_steps, steps_for_corr))

    assisted = poses.copy()
    assisted_grasp = grasp
    effective_close_idx = close_idx
    ramp_delayed = False
    hold_end_idx = close_idx

    if close_idx - start_idx < required_ramp_steps:
        ramp_delayed = True
        effective_close_idx = start_idx + required_ramp_steps
        target_close_pos = close_pos + correction
        start_pos = np.asarray(poses[start_idx, :3, 3], dtype=np.float64)
        progress = np.arange(required_ramp_steps + 1, dtype=np.float64) / required_ramp_steps
        weights = _smoothstep(progress)
        assisted[start_idx: effective_close_idx + 1, :3, 3] = (
            (1.0 - weights[:, None]) * start_pos[None, :]
            + weights[:, None] * target_close_pos[None, :]
        )
        rot_keyframes = Rotation.from_matrix(
            np.stack((poses[start_idx, :3, :3], close_pose[:3, :3]), axis=0)
        )
        assisted[start_idx: effective_close_idx + 1, :3, :3] = Slerp(
            [0.0, 1.0], rot_keyframes
        )(np.clip(weights, 0.0, 1.0)).as_matrix()
        approach_arc_length_m = float(np.linalg.norm(target_close_pos - start_pos))

        hold_end_idx = min(len(poses), effective_close_idx + max(1, hold_steps))
        assisted[effective_close_idx:hold_end_idx, :3, 3] = target_close_pos
        assisted[effective_close_idx:hold_end_idx, :3, :3] = close_pose[:3, :3]

        if hold_end_idx < len(poses):
            tail_len = len(poses) - hold_end_idx
            src_indices = np.minimum(
                len(poses) - 1,
                close_idx + 1 + np.arange(tail_len, dtype=np.int64),
            )
            assisted[hold_end_idx:] = poses[src_indices]
            assisted[hold_end_idx:, :3, 3] += correction

        grasp_arr = np.asarray(grasp, dtype=np.float32)
        grasp_1d = grasp_arr.reshape(-1)
        close_val = float(grasp_1d[close_idx])
        open_cap = float(min(0.35, max(0.0, settings["grasp_threshold"] - 0.15)))
        new_grasp = grasp_1d.copy()
        new_grasp[start_idx:effective_close_idx] = np.minimum(
            grasp_1d[start_idx:effective_close_idx], open_cap
        )
        new_grasp[effective_close_idx:hold_end_idx] = close_val
        if hold_end_idx < len(poses):
            new_grasp[hold_end_idx:] = grasp_1d[src_indices]
        assisted_grasp = new_grasp.reshape(grasp_arr.shape)
    elif close_idx == start_idx:
        assisted[start_idx:, :3, 3] += correction
        approach_arc_length_m = 0.0
    else:
        seg_lengths = np.linalg.norm(
            np.diff(poses[start_idx: close_idx + 1, :3, 3], axis=0), axis=1
        )
        cum_lengths = np.concatenate(([0.0], np.cumsum(seg_lengths)))
        approach_arc_length_m = float(cum_lengths[-1])
        if approach_arc_length_m > 1e-4:
            progress = cum_lengths / approach_arc_length_m
        else:
            progress = np.arange(close_idx - start_idx + 1, dtype=np.float64) / (close_idx - start_idx)
        weights = _smoothstep(progress)
        assisted[start_idx: close_idx + 1, :3, 3] += weights[:, None] * correction
        assisted[close_idx + 1 :, :3, 3] += correction

    return assisted, assisted_grasp, {
        **({"rtc_delay": start_idx} if start_idx > 0 else {}),
        "target_object_key": target_key,
        "close_idx": close_idx,
        "effective_close_idx": effective_close_idx,
        "ramp_delayed": ramp_delayed,
        "hold_end_idx": hold_end_idx,
        "approach_arc_length_m": approach_arc_length_m,
        "dist_m": dist_m,
        "correction_cam_m": correction.tolist(),
        "volume_center_used": volume_center_used,
        "target_hand_pos_cam_m": target_hand_pos.tolist(),
        "volume_center_info": getattr(obj, "grasp_center_info", None)
        if volume_center_used
        else None,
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


def _canonical_prefix_poses(actions):
    """Decode one arm's row-major canonical actions into proper SE(3) poses."""
    if not np.isfinite(actions).all():
        raise ValueError("RTC continuation must be finite")
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], len(actions), axis=0)
    poses[:, :3, 3] = actions[:, :3]
    for pose, action in zip(poses, actions, strict=True):
        rotation = o6d_to_rotmat(action[3:9])
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or not np.isclose(
            np.linalg.det(rotation), 1.0, atol=1e-4
        ):
            raise ValueError("RTC continuation contains a degenerate 6D rotation")
        pose[:3, :3] = rotation
    return poses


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
        self.trajectory_smoothing = serving_config.deployment.get(
            "trajectory_smoothing", {}
        )
        self.rtc = serving_config.deployment.get("rtc", {"enabled": False})
        self.eval()

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse)
        self.policy._ode_graph_state = None
        self.policy.noise = self.fixed_noise
        self.policy.device = str(self.fixed_noise.device)
        return result

    def chunk_inference_spec(self):
        modes = (ExecutionMode.CHUNK,)
        if self._rtc_enabled():
            modes += (ExecutionMode.RTC_GUIDED,)
        return ChunkPolicySpec(
            prediction_steps=50,
            execution_steps=self.config.n_action_steps,
            modes=modes,
            current_observation_only=True,
            retains_session_state=True,
        )

    def _rtc_enabled(self):
        native = getattr(getattr(self, "config", None), "rtc_config", None)
        return bool(getattr(native, "enabled", False) or getattr(self, "rtc", {}).get("enabled", False))

    def _side_rtc_context(self, side, continuation, inference_delay, reference, alignment):
        if continuation is None:
            return None, None
        meta = rtc_request_metadata() or {}
        prefix_len = meta.get("rtc_prefix_len_by_side", {}).get(side, len(continuation))
        if type(prefix_len) is not int or not 0 <= prefix_len <= len(continuation):
            raise ValueError(f"Invalid RTC prefix length for {side}: {prefix_len!r}")
        settings = getattr(self, "rtc", {})
        horizon = settings.get("execution_horizon", 15)
        if prefix_len == 0 or horizon <= 0:
            return None, None
        offset = 10 if self.arm_mode == "bimanual" and side == "left" else 0
        prefix_poses = _canonical_prefix_poses(continuation[:prefix_len, offset:offset + 10])
        if side == "left":
            prefix_poses = mirror_pose(prefix_poses)
        context = {
            "prefix_9d": self.policy.encode_ee_prefix_in_ref(prefix_poses, reference, alignment),
            "inference_delay": int(meta.get("rtc_delay_by_side", {}).get(side, inference_delay)),
            "execution_horizon": horizon,
            "prefix_attention_schedule": settings.get("prefix_attention_schedule", "exp"),
            "max_guidance_weight": settings.get("max_guidance_weight", 5.0),
        }
        return context, prefix_poses

    @torch.no_grad()
    def predict_action_chunk(
        self, batch, *, inference_delay: int = 0,
        prev_chunk_left_over: torch.Tensor | None = None, **kwargs,
    ):
        rtc_context = kwargs.get("rtc_context")
        rtc_cfg = getattr(self, "rtc", None) or {}
        native = getattr(getattr(self, "config", None), "rtc_config", None)
        if (self._rtc_enabled() or rtc_context is not None or prev_chunk_left_over is not None) and (
            rtc_cfg.get("mode") == "trained" or getattr(native, "mode", None) == "trained"
            or (rtc_context or {}).get("mode") == "trained"
        ):
            raise NotImplementedError("Trained RTC is not yet implemented in HumanEgoPolicy")
        start = time.perf_counter()
        sides = ARM_SIDES[self.arm_mode]
        continuation = None
        if prev_chunk_left_over is not None:
            continuation = prev_chunk_left_over.detach().cpu().numpy()
            if continuation.ndim == 3 and continuation.shape[0] == 1:
                continuation = continuation[0]
            if continuation.ndim != 2 or continuation.shape[1] != 10 * len(sides):
                raise ValueError(f"RTC continuation must have shape (L, {10 * len(sides)})")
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
            side = sides[0]
            alignment = mirror_pose(self.T_align) if side == "left" else self.T_align
            probe_rtc = rtc_context
            if probe_rtc is None:
                probe_rtc, _ = self._side_rtc_context(side, continuation, inference_delay, None, alignment)
            prediction, done = self.policy.infer(
                x_rgb, ict, mask, uv, **({"rtc_context": probe_rtc} if probe_rtc is not None else {})
            )
            if not 0.0 <= done <= 1.0 or not all(
                np.isfinite(value).all() for value in prediction["right"]
            ):
                raise ValueError("ICTPolicy produced non-finite or invalid startup predictions")
            actions = torch.zeros(
                (1, 50, 10 * len(sides)), device=self.policy.device, dtype=torch.float32
            )
            if self._rtc_enabled():
                # A subsequent guided startup probe needs valid canonical rotations.
                actions[..., 3::10] = actions[..., 6::10] = 1.0
            return actions
        else:
            prepared = batch["observation.humanego.prepared"]
        logger.info(
            "policy_started %s active_sides=%s ode_steps=20 prediction_steps=50",
            request_tag(), prepared.active_sides,
        )
        chunks = []
        done_by_side = {}
        assisted_by_side = {}
        for side in sides:
            if side in prepared.active_sides:
                actions, done, assisted = self._predict_side(
                    prepared, side, continuation=continuation, inference_delay=inference_delay,
                    rtc_context=rtc_context,
                )
            else:
                actions, done, assisted = np.zeros((50, 10), np.float32), 0.0, False
            chunks.append(actions)
            done_by_side[side] = done
            assisted_by_side[side] = assisted
        done = min((done_by_side[side] for side in prepared.active_sides), default=0.0)
        any_assisted = any(assisted_by_side[side] for side in prepared.active_sides)
        record_done_probability(done, done_by_side if self.arm_mode == "bimanual" else None)
        record_grasp_assisted(
            any_assisted, assisted_by_side if self.arm_mode == "bimanual" else None
        )
        actions = np.concatenate(chunks, axis=-1)
        grasp = actions[:, 9::10]
        logger.info(
            "policy_completed %s done=%s inference_s=%.4f grasp_range=[%.5f,%.5f] "
            "first_action=%s last_action=%s done_by_side=%s grasp_assisted=%s",
            request_tag(),
            done,
            time.perf_counter() - start,
            float(grasp.min()),
            float(grasp.max()),
            actions[0].astype(np.float64).round(5).tolist(),
            actions[-1].astype(np.float64).round(5).tolist(),
            done_by_side,
            assisted_by_side,
        )
        return torch.as_tensor(actions, device=self.policy.device).unsqueeze(0)

    def _predict_side(self, prepared, side, *, continuation=None, inference_delay=0, rtc_context=None):
        scene = prepared.scenes[side]
        image = prepared.clean_bgrs[side]
        # S @ (EE @ alignment) @ S = (S @ EE @ S) @ (S @ alignment @ S).
        alignment = mirror_pose(self.T_align) if side == "left" else self.T_align
        reference = (
            scene.reference_anchor if self.policy.frame_mode == "anchor_frame" else None
        )
        prefix_poses = None
        if rtc_context is None:
            rtc_context, prefix_poses = self._side_rtc_context(
                side, continuation, inference_delay, reference, alignment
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
        ode_started = time.perf_counter()
        prediction, done = self.policy.infer(
            x_rgb, ict, mask, uv, **({"rtc_context": rtc_context} if rtc_context is not None else {})
        )
        ode_s = time.perf_counter() - ode_started
        rtc_metrics = rtc_context.get("metrics") if rtc_context is not None else None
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
        rtc_delay = rtc_metrics["inference_delay"] if rtc_metrics is not None else 0
        poses, grasp, assist = _assist_grasp_poses(
            poses, grasp, scene, alignment, grasp_assist_for_side(self.grasp_assist, side),
            rtc_delay=rtc_delay,
        )
        if assist is not None:
            logger.info(
                "grasp_assist_applied %s side=%s target=%s close_step=%d "
                "effective_close_step=%d ramp_delayed=%s "
                "approach_arc_length_m=%.4f dist_m=%.4f correction_cam_m=%s",
                request_tag(),
                side,
                assist["target_object_key"],
                assist["close_idx"],
                assist["effective_close_idx"],
                assist["ramp_delayed"],
                assist["approach_arc_length_m"],
                assist["dist_m"],
                assist["correction_cam_m"],
            )
            if trace:
                trace.json(f"{output_dir}/grasp_assist.json", assist)
                trace.array(f"{output_dir}/assisted_ee_actions.npy", _pack_actions(poses, grasp))
        if rtc_metrics is not None:
            if prefix_poses is None:
                prefix_poses = np.stack([
                    self.policy.decode_ee_in_cam(row[:3], row[3:9], reference, alignment)
                    for row in rtc_context["prefix_9d"]
                ])
            d = min(rtc_delay, len(prefix_poses) - 1, len(poses) - 1)
            pos_errors = np.linalg.norm(poses[:d + 1, :3, 3] - prefix_poses[:d + 1, :3, 3], axis=1) * 1000
            rot_error = Rotation.from_matrix(prefix_poses[d, :3, :3].T @ poses[d, :3, :3]).magnitude()
            diagnostics = {
                **rtc_metrics,
                "side": side,
                "prefix_len": len(prefix_poses),
                "execution_horizon": rtc_context["execution_horizon"],
                "schedule": rtc_context["prefix_attention_schedule"],
                "max_guidance_weight": rtc_context["max_guidance_weight"],
                "ode_s": ode_s,
                "seam_step": d,
                "prefix_err_pos_mm": float(pos_errors[-1]),
                "prefix_err_pos_mean_mm": float(pos_errors.mean()),
                "prefix_err_rot_deg": float(np.degrees(rot_error)),
                "prev_assisted": (rtc_request_metadata() or {}).get("rtc_prev_assisted_by_side", {}).get(side),
            }
            logger.info("rtc_guided_applied %s %s", request_tag(), diagnostics)
            if trace:
                trace.json(f"{output_dir}/rtc.json", diagnostics)
        if side == "left":
            poses = mirror_pose(poses)
        actions = _pack_actions(poses, grasp)
        if not np.isfinite(actions).all():
            raise ValueError("ICTPolicy produced a non-finite post-processed action chunk")
        return actions, float(done), assist is not None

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
