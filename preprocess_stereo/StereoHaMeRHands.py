"""Fit a fixed-scale HaMeR skeleton to calibrated binocular observations."""

from pathlib import Path
import tempfile

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from ._common import frame_dir, read_image, project, transform_points, unproject, write_json


_PALM_PAIRS = ((0, 5), (0, 9), (0, 13), (0, 17), (5, 9), (9, 13), (13, 17), (5, 17))
_CORE = (0, 1, 2, 5, 9, 13, 17)


class StereoHandSolver:
    @staticmethod
    def sample_joint_depths(kpts_2d, depth_m, cfg):
        radius = int(cfg.get("depth_patch_radius_px", 3))
        threshold = float(cfg.get("depth_edge_grad_thresh_m", 0.04))
        mad_k = float(cfg.get("depth_mad_k", 2.5))
        height, width = depth_m.shape
        z_obs = np.zeros(len(kpts_2d))
        depth_std = np.full(len(kpts_2d), np.inf)
        for joint, uv in enumerate(kpts_2d):
            if not np.isfinite(uv).all():
                continue
            x, y = np.rint(uv).astype(int)
            if not (0 <= x < width and 0 <= y < height):
                continue
            # Include a one-pixel halo when evaluating gradients on the patch boundary.
            x0, x1 = max(0, x - radius), min(width, x + radius + 1)
            y0, y1 = max(0, y - radius), min(height, y + radius + 1)
            hx, hy = max(0, x0 - 1), max(0, y0 - 1)
            block = depth_m[hy:y1 + 1, hx:x1 + 1]
            finite = np.isfinite(block) & (block > 0)
            clean = np.where(finite, block, 0)
            edge = np.zeros_like(finite)
            for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
                steep = finite[a] & finite[b] & (np.abs(clean[a] - clean[b]) > threshold)
                edge[a] |= steep
                edge[b] |= steep
            patch = np.s_[y0 - hy:y1 - hy, x0 - hx:x1 - hx]
            samples = block[patch][(finite & ~edge)[patch]]
            if len(samples) < 3:
                continue
            median = np.median(samples)
            deviation = np.abs(samples - median)
            samples = samples[deviation <= max(0.002, mad_k * 1.4826 * np.median(deviation))]
            if len(samples) >= 3:
                z_obs[joint] = np.median(samples)
                depth_std[joint] = np.std(samples)
        return z_obs, z_obs > 0, depth_std

    @staticmethod
    def calibrate_sequence_scale(frame_observations, cfg):
        """Each observation supplies j_rel_mano, kpts_2d_left, z_obs, z_valid and K_left."""
        stats = {"used_frames": 0, "bone_samples": 0, "status": "disabled", "scale_star": 1.0}
        if not cfg.get("enable_sequence_scale_calib", True):
            return 1.0, stats
        ratios, weights = [], []
        for obs in frame_observations:
            uv, depth = np.asarray(obs["kpts_2d_left"]), np.asarray(obs["z_obs"])
            valid = (np.asarray(obs["z_valid"], dtype=bool) & np.isfinite(depth)
                     & (depth > 0) & np.isfinite(uv).all(axis=1))
            if np.count_nonzero(valid) < cfg.get("min_valid_depth_joints", 4):
                continue
            joints = np.asarray(obs["j_rel_mano"])
            points = unproject(uv, depth, obs["K_left"])
            std = obs.get("depth_std", np.zeros(len(depth)))
            count_before = len(ratios)
            for a, b in _PALM_PAIRS:
                if not (valid[a] and valid[b]):
                    continue
                nominal = np.linalg.norm(joints[a] - joints[b])
                measured = np.linalg.norm(points[a] - points[b])
                if nominal <= 1e-6 or not np.isfinite(measured) or measured <= 1e-6:
                    continue
                uncertainty = np.hypot(std[a], std[b])
                ratios.append(measured / nominal)
                weights.append(nominal / max(0.003, uncertainty) if np.isfinite(uncertainty) else nominal)
            stats["used_frames"] += int(len(ratios) > count_before)
        stats["bone_samples"] = len(ratios)
        if not ratios or stats["used_frames"] < cfg.get("scale_calib_min_frames", 15):
            stats["status"] = "insufficient_observations"
            return 1.0, stats
        order = np.argsort(ratios)
        cumulative = np.cumsum(np.asarray(weights)[order])
        raw = float(np.asarray(ratios)[order][np.searchsorted(cumulative, cumulative[-1] / 2)])
        scale = float(np.clip(raw, *cfg.get("scale_bounds", (0.75, 1.35))))
        stats.update(status="calibrated", scale_star=scale, raw_scale=raw)
        return scale, stats

    @staticmethod
    def solve_frame_pose(j_rel_mano, kpts_2d_left, z_obs, z_valid, K_left, scale, cfg,
                         prev_state=None, right_obs=None, rig=None):
        joints = np.asarray(j_rel_mano, dtype=float) * scale
        uv = np.asarray(kpts_2d_left, dtype=float)
        z_obs = np.asarray(z_obs, dtype=float)
        uv_valid = np.isfinite(uv).all(axis=1)
        observed = np.asarray(z_valid, dtype=bool) & uv_valid & (z_obs > 0) & np.isfinite(z_obs)
        if np.count_nonzero(uv_valid) < 4 or not np.isfinite(joints).all():
            raise ValueError("Hand pose needs finite MANO joints and at least four left landmarks")
        minimum = int(cfg.get("min_valid_depth_joints", 4))
        max_depth_error = float(cfg.get("max_depth_residual_m", 0.06))
        right = None if right_obs is None or rig is None else np.asarray(right_obs, dtype=float)
        right_valid = None if right is None else np.isfinite(right).all(axis=1)
        use_right = right_valid is not None and np.count_nonzero(right_valid) >= 4
        uv_scale = float(cfg.get("huber_2d_px", 8.0))
        depth_scale = float(cfg.get("huber_depth_m", 0.025))
        joint_weight = np.full(len(joints), cfg.get("tip_joint_weight", 0.6), dtype=float)
        joint_weight[list(_CORE)] = cfg.get("core_joint_weight", 2.0)

        def positions(params):
            return Rotation.from_rotvec(params[:3]).apply(joints) + params[3:]

        previous = None
        if prev_state is not None:
            previous = np.r_[prev_state["rotvec_delta"], prev_state["translation"]]
        mono_candidates = []
        if previous is not None:
            mono_candidates.append(previous)
        try:
            ok, rot, translation = cv2.solvePnP(
                np.ascontiguousarray(joints[uv_valid]), np.ascontiguousarray(uv[uv_valid]),
                np.asarray(K_left, dtype=float), None, flags=cv2.SOLVEPNP_SQPNP,
            )
            if ok:
                mono_candidates.append(np.r_[rot.ravel(), translation.ravel()])
        except cv2.error:
            pass
        center = np.median(uv[uv_valid], axis=0)
        mono_candidates.append(np.r_[np.zeros(3), unproject(center, 0.6, K_left)])
        stereo_candidates = list(mono_candidates)
        if np.count_nonzero(observed) >= minimum:
            points = unproject(uv[observed], z_obs[observed], K_left)
            for candidate in mono_candidates:
                rotated = Rotation.from_rotvec(candidate[:3]).apply(joints[observed])
                stereo_candidates.append(np.r_[candidate[:3], np.median(points - rotated, axis=0)])

        def optimize(inliers, candidates):
            anchored = np.count_nonzero(inliers) >= minimum

            def residual(params):
                xyz = positions(params)
                parts = [
                    ((project(xyz[uv_valid], K_left) - uv[uv_valid])
                     * cfg.get("weight_2d_px", 1.0) / uv_scale).ravel(),
                    cfg.get("weight_rot_reg", 2.0) * params[:3] / uv_scale,
                    100 * np.minimum(xyz[:, 2] - 0.01, 0),
                ]
                if anchored:
                    depth_weight = cfg.get("weight_depth_m", 120.0) / (120.0 * depth_scale)
                    parts.append((xyz[inliers, 2] - z_obs[inliers]) * depth_weight
                                 * np.sqrt(joint_weight[inliers]))
                    if use_right:
                        right_xyz = transform_points(rig.T_left_to_right, xyz[right_valid])
                        parts.append(((project(right_xyz, rig.k_right) - right[right_valid])
                                      * cfg.get("weight_right_2d_px", 0.8) / uv_scale).ravel())
                elif previous is not None:
                    # A weak prior on model correction and wrist translation in the current eye.
                    parts.extend(((params[:3] - previous[:3]) * 0.2,
                                  (params[3:] - previous[3:]) * 4.0))
                return np.concatenate(parts)

            def huber_cost(params):
                error = np.abs(residual(params))
                return np.sum(np.where(error <= 1, 0.5 * error ** 2, error - 0.5))

            initial = min(candidates, key=huber_cost)
            solution = least_squares(residual, initial, loss="huber", f_scale=1.0, max_nfev=100)
            return solution.x

        inliers = observed.copy()
        anchored = np.count_nonzero(inliers) >= minimum
        params = optimize(inliers, stereo_candidates if anchored else mono_candidates)
        xyz = positions(params)
        if anchored:
            inliers &= np.abs(xyz[:, 2] - z_obs) <= max_depth_error
            if not np.array_equal(inliers, observed):
                anchored = np.count_nonzero(inliers) >= minimum
                params = optimize(inliers, [params, *stereo_candidates] if anchored else mono_candidates)
                xyz = positions(params)

        if anchored and cfg.get("allow_tip_depth_refine", True):
            limit = float(cfg.get("tip_refine_max_diff_m", 0.025))
            for tip, parent in ((4, 3), (8, 7)):
                delta = z_obs[tip] - xyz[tip, 2]
                if not inliers[tip] or abs(delta) > limit:
                    continue
                bone = np.linalg.norm(xyz[tip] - xyz[parent])
                # Keep the solved pinhole ray and reject changes to distal bone length.
                z = xyz[tip, 2] + np.clip(0.35 * delta, -0.2 * bone, 0.2 * bone)
                refined = xyz[tip] * (z / xyz[tip, 2])
                if abs(np.linalg.norm(refined - xyz[parent]) - bone) <= 0.15 * bone:
                    xyz[tip] = refined

        errors_px = np.linalg.norm(project(xyz[uv_valid], K_left) - uv[uv_valid], axis=1)
        mode = ("stereo_depth_plus_right" if use_right else "stereo_depth") if anchored else "mono_scaled_fallback"
        diagnostics = {"mode": mode, "reproj_err_px": float(np.median(errors_px)),
                       "depth_err_m": float(np.median(np.abs(xyz[inliers, 2] - z_obs[inliers])))
                       if anchored else None,
                       "num_depth_joints": int(np.count_nonzero(inliers)),
                       "rotvec_delta": params[:3].tolist(), "translation": params[3:].tolist(),
                       "midpoint_z_m": float(np.mean(xyz[[4, 8], 2]))}
        return xyz, diagnostics


class StereoHaMeRHandsGenerator:
    def __init__(self, session, hand_cfg_path, stereo_cfg, camera, rig, *, keep_models_loaded=False):
        from preprocess.HaMeRHands import HaMeRHandsGenerator

        self.session = Path(session)
        self.cfg = stereo_cfg
        self.camera = camera
        self.rig = rig
        # Reuse detector selection, HaMeR, wrist/midpoint construction and sequence cleaning.
        self.shared = HaMeRHandsGenerator(str(self.session), str(hand_cfg_path), camera,
                                          keep_models_loaded=keep_models_loaded)
        if not self.shared.hamer_model.is_available:
            raise RuntimeError("Stereo hands require HaMeR weights and its model dependencies")
        self.detector_name = self.shared._detector_name

    def _observe(self, cam, depth):
        image = cv2.cvtColor(cam.img, cv2.COLOR_BGR2RGB)
        observations = {}
        right_detections = []
        if self.cfg.get("enable_right_reproj_check", False):
            right = read_image(frame_dir(self.session, cam.idx) / "rgb_right.png")
            right_detections = self.shared.detector.detect(cv2.cvtColor(right, cv2.COLOR_BGR2RGB))
        for det in self.shared.detector.detect(image):
            side = det["label"].lower()
            if self.shared.cfg.hand_selection in ("left", "right") and side != self.shared.cfg.hand_selection:
                continue
            result = self.shared.hamer_model.predict_from_crop(
                image, det["bbox"], is_right=det["is_right_int"],
                focal_length=float(np.mean([cam.k[0, 0], cam.k[1, 1]])),
            )
            if result is None or not np.isfinite(result["joints_3d"]).all():
                continue
            # Do not multiply by HaMeR's raw monocular confidence: on high-res PICO frames its
            # hardcoded focal length puts raw wrist_z > 3.0m and triggers a 0.15 floor, whereas
            # stereo depth replaces monocular Z. Downweight only when core palm joints are off-screen.
            confidence = max(0.5, float(det["confidence"])) if det.get("ego_mode") else float(det["confidence"])
            # Prefer HaMeR's MANO-consistent 2D projections when finite and in-bounds so
            # 2D targets match MANO joint semantics (avoiding ViTPose occluded/COCO offsets),
            # falling back to detector landmarks where needed.
            h_img, w_img = image.shape[:2]
            hamer_uv = np.asarray(result["joints_2d"], dtype=float)
            det_uv = np.asarray(det["landmarks_2d"], dtype=float)
            hamer_ok = (np.isfinite(hamer_uv).all(axis=1)
                        & (hamer_uv[:, 0] >= 0) & (hamer_uv[:, 0] < w_img)
                        & (hamer_uv[:, 1] >= 0) & (hamer_uv[:, 1] < h_img))
            uv = np.where(hamer_ok[:, None], hamer_uv, det_uv)
            in_bounds = (np.isfinite(uv).all(axis=1)
                         & (uv[:, 0] >= 0) & (uv[:, 0] < w_img)
                         & (uv[:, 1] >= 0) & (uv[:, 1] < h_img))
            core_visible = int(np.count_nonzero(in_bounds[list(_CORE)]))
            if core_visible < 4:
                confidence *= core_visible / float(len(_CORE))
            if np.count_nonzero(np.isfinite(uv).all(axis=1)) < 4:
                continue
            if side in observations and confidence <= observations[side]["confidence"]:
                continue
            joints = np.asarray(result["joints_3d"], dtype=float)
            z, valid, std = StereoHandSolver.sample_joint_depths(uv, depth, self.cfg)
            candidates = []
            for right_det in right_detections:
                if right_det["label"] != det["label"]:
                    continue
                right_uv = np.array(right_det["landmarks_2d"], dtype=float, copy=True)
                residual = self.rig.sampson_epipolar_error(uv, right_uv)
                finite = residual[np.isfinite(residual)]
                if len(finite) >= 4:
                    right_uv[~(residual <= self.cfg.get("epipolar_match_max_px", 6))] = np.nan
                    candidates.append((float(np.median(finite)), right_uv))
            best = min(candidates, key=lambda item: item[0], default=(np.inf, None))
            observations[side] = {"j_rel_mano": joints - joints[0], "kpts_2d_left": uv,
                                  "z_obs": z, "z_valid": valid, "depth_std": std, "K_left": cam.k,
                                  "confidence": confidence, "right_obs": best[1]
                                  if best[0] <= self.cfg.get("epipolar_match_max_px", 6) else None}
        return observations

    def _populate_interpolated_world_kinematics(self, hands):
        """Fill raw world-space fields on gap-interpolated frames before AriaHandsOptimizer."""
        for idx, frame in enumerate(hands.hands):
            c2w = self.camera.cam.frames[idx].c2w
            rot_c2w, trans_c2w = c2w[:3, :3], c2w[:3, 3]
            for attr in ("hand_l", "hand_r"):
                h = getattr(frame, attr)
                if h is None or h.wrist_pose_raw_world is not None or h.wrist_pose is None:
                    continue
                h.c2w = c2w
                p_world = rot_c2w @ h.wrist_pose[:3, 3] + trans_c2w
                r_world = rot_c2w @ h.wrist_pose[:3, :3]
                h.wrist_pose_raw_world = np.eye(4)
                h.wrist_pose_raw_world[:3, :3] = r_world
                h.wrist_pose_raw_world[:3, 3] = p_world
                if h.hand_keypoints_3d is not None and len(h.hand_keypoints_3d) >= 9:
                    thumb_w = rot_c2w @ h.hand_keypoints_3d[0] + trans_c2w
                    index_w = rot_c2w @ h.hand_keypoints_3d[1] + trans_c2w
                    thumb_base_w = rot_c2w @ h.hand_keypoints_3d[6] + trans_c2w
                    index_base_w = rot_c2w @ h.hand_keypoints_3d[8] + trans_c2w
                    midpoint_w = 0.5 * (thumb_w + index_w)
                    h.thumb_translation_raw_world = thumb_w
                    h.index_translation_raw_world = index_w
                    h.thumb_base_raw_world = thumb_base_w
                    h.index_base_raw_world = index_base_w
                    h.midpoint_translation_raw_world = midpoint_w
                    r_mid = self.shared.mid_frame_builder.build(
                        thumb_w=thumb_w, index_w=index_w,
                        thumb_base_w=thumb_base_w, index_base_w=index_base_w,
                        wrist_w=p_world, midpoint_w=midpoint_w, prev_R=None,
                    )
                    if r_mid is None:
                        r_mid = r_world.copy()
                    h.midpoint_pose_raw_world = np.eye(4)
                    h.midpoint_pose_raw_world[:3, :3] = r_mid
                    h.midpoint_pose_raw_world[:3, 3] = midpoint_w
                    h.midpoint_orientation_raw_world = r_mid.flatten()

    @staticmethod
    def enforce_midpoint_forward_orientation(hands, dt):
        """Prevent 180-degree Z-rotations that point gripper +Y backward toward the forearm.

        MidpointFrameBuilder and AriaHandsOptimizer's EMA flip X/Y signs to keep adjacent
        frames continuous; a noisy entry frame can therefore lock +Y backward for the entire
        segment. Physical fingers always extend forward from wrist to MCP base midpoint, so
        any frame with dot(Y_opt, base_mid - wrist) < 0 is rotated 180 deg around Z
        (negating X and Y while preserving det(R) = +1 and Z).
        """
        from preprocess.AriaHandsOptimizer import AriaHandsOptimizer

        for attr in ("hand_l", "hand_r"):
            fixed = 0
            seg_hands = []
            for frame in hands.hands:
                h = getattr(frame, attr)
                seg_hands.append(h)
                if h is None:
                    continue
                for pose_attr, ori_attr, wr_attr, tb_attr, ib_attr in (
                    ("midpoint_pose_raw_world", "midpoint_orientation_raw_world",
                     "wrist_pose_raw_world", "thumb_base_raw_world", "index_base_raw_world"),
                    ("midpoint_pose_opt_world", "midpoint_orientation_opt_world",
                     "wrist_pose_opt_world", "thumb_base_opt_world", "index_base_opt_world"),
                ):
                    pose = getattr(h, pose_attr, None)
                    wrist = getattr(h, wr_attr, None)
                    tb = getattr(h, tb_attr, None)
                    ib = getattr(h, ib_attr, None)
                    if pose is None or wrist is None or tb is None or ib is None:
                        continue
                    pose = np.asarray(pose, dtype=np.float64).reshape(4, 4).copy()
                    wrist_p = np.asarray(wrist, dtype=np.float64).reshape(4, 4)[:3, 3]
                    arm_vec = 0.5 * (np.asarray(tb, dtype=np.float64) + np.asarray(ib, dtype=np.float64)) - wrist_p
                    if np.linalg.norm(arm_vec) < 1e-5:
                        continue
                    if float(np.dot(pose[:3, 1], arm_vec)) < 0.0:
                        pose[:3, 0] = -pose[:3, 0]
                        pose[:3, 1] = -pose[:3, 1]
                        setattr(h, pose_attr, pose)
                        setattr(h, ori_attr, pose[:3, :3].flatten())
                        if pose_attr == "midpoint_pose_opt_world":
                            fixed += 1
            if fixed:
                print(f"║ [StereoHands] Corrected {fixed} backward-flipped {attr} midpoint frames")
                AriaHandsOptimizer._assign_angular_vel_from_rot(seg_hands, dt, key="midpoint")

    def _grasp(self, joints, anchored):
        pinch = np.linalg.norm(joints[4] - joints[8])
        palm = np.linalg.norm(joints[9] - joints[0])
        metric = pinch < self.shared.cfg.grasp_threshold
        ratio = pinch < palm * self.cfg.get("grasp_ratio_thresh", 1.0) if palm > 0.01 else metric
        mode = self.cfg.get("grasp_mode", "hybrid")
        if mode == "metric":
            return int(metric)
        if mode == "ratio":
            return int(ratio)
        if mode == "hybrid":
            return int(metric and ratio if anchored else ratio)
        raise ValueError(f"Unknown grasp_mode: {mode}")

    def run(self):
        from preprocess.AriaHands import AriaHandsGenerator
        from preprocess.AriaHandsOptimizer import AriaHandsOptimizer
        from preprocess.AriaHandsTypes import AriaHands, AriaHandsData
        from preprocess.HaMeRHands import remap_mp_to_aria
        from .StereoDepth import read_depth

        print(f"║ [StereoHands] Collecting {self.detector_name} and HaMeR observations")
        observations = []
        for cam in tqdm(self.camera.cam, total=len(self.camera), desc="Stereo hand observations"):
            depth = read_depth(frame_dir(self.session, cam.idx) / "depth_stereo.png")
            observations.append(self._observe(cam, depth))
        scales, calibration = {}, {}
        for side in ("left", "right"):
            scales[side], calibration[side] = StereoHandSolver.calibrate_sequence_scale(
                (frame[side] for frame in observations if side in frame and frame[side]["confidence"] >= 0.3),
                self.cfg,
            )
        diagnostics, previous = [], {}
        previous_c2w = None
        hands = AriaHands(mps_path=str(self.session))
        dt = 1.0 / self.camera.fps
        print(f"║ [StereoHands] Fitting metric hand poses at sequence scales {scales}")
        for idx, obs in enumerate(tqdm(observations, desc="Stereo hand pose fit")):
            ts = self.camera.tss[idx]
            c2w = self.camera.cam.frames[idx].c2w
            frame = AriaHandsData(idx, ts)
            report = {"idx": idx, "hands": {}}
            for side, attr in (("left", "hand_l"), ("right", "hand_r")):
                if side not in obs:
                    previous.pop(side, None)
                    continue
                data = obs[side]
                prior = previous.get(side)
                if prior is not None:
                    previous_to_current = np.linalg.solve(c2w, previous_c2w)
                    prior = {**prior, "translation": transform_points(
                        previous_to_current, prior["translation"]
                    )}
                joints, diag = StereoHandSolver.solve_frame_pose(
                    data["j_rel_mano"], data["kpts_2d_left"], data["z_obs"], data["z_valid"],
                    data["K_left"], scales[side], self.cfg, prior, data["right_obs"], self.rig,
                )
                previous[side] = diag
                uv = np.where(np.isfinite(data["kpts_2d_left"]), data["kpts_2d_left"], project(joints, data["K_left"]))
                output = self.shared._build_hand_data(
                    remap_mp_to_aria(joints), remap_mp_to_aria(np.column_stack((uv, np.zeros(21))))[:, :2],
                    data["confidence"], c2w, data["K_left"], self.camera.h, self.camera.w,
                    is_right=(side == "right"),
                )
                output.grasp_state = self._grasp(joints, diag["mode"] != "mono_scaled_fallback")
                setattr(frame, attr, output)
                report["hands"][side] = {**diag, "scale_star": scales[side]}
            self.shared._compute_and_assign_vel(frame, c2w, dt)
            hands.hands.append(frame)
            hands.tss.append(ts)
            diagnostics.append(report)
            previous_c2w = c2w
        self.shared._filter_by_confidence(hands, conf_th=0.3)
        self.shared._interpolate_hand_trajectories(hands, max_gap=self.shared.cfg.hand_interp_max_gap * 2)
        self._populate_interpolated_world_kinematics(hands)
        self.shared._suppress_short_hands(hands, min_frames=max(5, self.shared.cfg.hand_min_frames // 3))
        self.shared._smooth_grasp_detection(hands, size=self.shared.cfg.grasp_smooth_win)
        AriaHandsGenerator._apply_hand_selection(self.shared, hands)
        AriaHandsOptimizer(self.shared.cfg, dt).run(hands)
        self.enforce_midpoint_forward_orientation(hands, dt)
        self.shared._smooth_grasp_detection(hands, size=self.shared.cfg.grasp_smooth_win)
        for frame, row in zip(hands.hands, diagnostics):
            for side, attr in (("left", "hand_l"), ("right", "hand_r")):
                if getattr(frame, attr) is None:
                    row["hands"].pop(side, None)

        # Preserve the existing serializer's schema, then atomically publish both aliases.
        from dataclasses import replace
        from ._common import atomic_write_text

        prep = self.session / "preprocess"
        with tempfile.TemporaryDirectory(dir=prep) as temporary:
            replace(hands, mps_path=temporary).save_hands_json(filename="hamer_hands.json")
            for idx in range(len(hands)):
                content = (frame_dir(temporary, idx) / "hamer_hands.json").read_text(encoding="utf-8")
                folder = frame_dir(self.session, idx)
                for name in ("hamer_hands.json", "aria_hands.json"):
                    atomic_write_text(folder / name, content)
        write_json(prep / "stereo_hands_diagnostics.json",
                   {"detector": self.detector_name, "scale_calibration": calibration, "frames": diagnostics})
        return hands
