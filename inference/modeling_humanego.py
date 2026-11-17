"""Native serving adapter; all neural inference remains in the original ICTPolicy."""

import logging
import time

import numpy as np
import torch
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.inference import ChunkPolicySpec, ExecutionMode
from scipy.spatial.transform import Rotation, Slerp

from .config import InferenceConfig
from .configuration_humanego import HumanEgoConfig
from .data_types import PreparedObservation
from .diagnostics import current_trace
from .policy import ICTPolicy
from .runtime_logging import record_done_probability, request_tag

logger = logging.getLogger(__name__)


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
        self.trajectory_smoothing = serving_config.deployment.get(
            "trajectory_smoothing", {}
        )
        self.eval()

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse)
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
            if not np.isfinite(done) or not all(
                np.isfinite(value).all() for value in prediction["right"]
            ):
                raise ValueError("ICTPolicy produced non-finite startup predictions")
            return torch.zeros(
                (1, 50, 10), device=self.policy.device, dtype=torch.float32
            )
        else:
            prepared = batch["observation.humanego.prepared"]
        logger.info("policy_started %s ode_steps=20 prediction_steps=50", request_tag())
        scene = prepared.scene
        reference = (
            scene.reference_anchor if self.policy.frame_mode == "anchor_frame" else None
        )
        x_rgb = self.policy.prepare_image(prepared.clean_bgr)
        ict, mask = self.policy.build_ict(
            {"right": scene.hand_in_cam},
            {"right": scene.gripper},
            scene.objects,
            anchor_key=scene.model_anchor_key,
            reference_anchor=reference,
        )
        h, w = prepared.clean_bgr.shape[:2]
        uv = self.policy.compute_anchor_uv(
            scene.objects[scene.model_anchor_key], prepared.K, w, h
        )
        trace = current_trace()
        if trace:
            trace.array("model/image_rgb_float32.npy", x_rgb)
            pixels = (
                (x_rgb[0].detach().cpu().permute(1, 2, 0).numpy() * 255)
                .round()
                .astype(np.uint8)
            )
            trace.image("model/image_rgb.png", pixels, rgb=True)
            trace.arrays(
                "model/inputs.npz",
                ict=ict,
                ict_mask=mask,
                anchor_uv=np.array([]) if uv is None else uv,
                fixed_noise=self.policy.noise,
            )
        prediction, done = self.policy.infer(x_rgb, ict, mask, uv)
        pos, rot, grasp = prediction["right"]
        if trace:
            trace.arrays(
                "model/prediction.npz",
                reference_position_normalized=pos,
                reference_rotation6d=rot,
                grasp=grasp,
                done=done,
            )
        poses = np.stack(
            [
                self.policy.decode_ee_in_cam(p, r, reference, self.T_align)
                for p, r in zip(pos, rot, strict=True)
            ]
        )
        actions = np.concatenate(
            [
                poses[:, :3, 3],
                poses[:, :3, :2].reshape(50, 6),
                np.asarray(grasp).reshape(50, 1),
            ],
            axis=-1,
        )
        if trace:
            trace.array("output/predicted_ee_actions.npy", actions)
        if (
            actions.shape != (50, 10)
            or not np.isfinite(actions).all()
            or not 0.0 <= done <= 1.0
        ):
            raise ValueError(
                "ICTPolicy produced a non-finite or malformed action chunk"
            )
        smoothing = self.trajectory_smoothing
        if smoothing.get("enabled", False):
            # The scene stores the measured EE pose in the model hand convention.
            measured_ee = scene.hand_in_cam @ np.linalg.inv(self.T_align)
            smoothed = _smooth_ee_poses(
                poses,
                measured_ee,
                alpha_pos=smoothing["alpha_pos"],
                alpha_rot=smoothing["alpha_rot"],
            )
            actions[:, :3] = smoothed[:, :3, 3]
            actions[:, 3:9] = smoothed[:, :3, :2].reshape(50, 6)
        record_done_probability(float(done))
        logger.info(
            "policy_completed %s done=%s inference_s=%.4f grasp_range=[%.5f,%.5f] first_action=%s last_action=%s",
            request_tag(),
            done,
            time.perf_counter() - start,
            float(actions[:, -1].min()),
            float(actions[:, -1].max()),
            actions[0].astype(np.float64).round(5).tolist(),
            actions[-1].astype(np.float64).round(5).tolist(),
        )
        return torch.as_tensor(
            actions, dtype=torch.float32, device=self.policy.device
        ).unsqueeze(0)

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
