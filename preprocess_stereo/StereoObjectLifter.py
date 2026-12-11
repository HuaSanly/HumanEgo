"""Fuse masked binocular measurements in world coordinates and estimate object poses."""

from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ._common import project, read_image, read_json, transform_points, unproject, write_image, write_json
from .pose_estimators import PoseEstimationInput, estimate_pose, resolve_pose_method
from .StereoDepth import read_depth


def _mask_at(source):
    if isinstance(source, np.ndarray):
        return source.astype(bool)
    path = Path(source)
    return read_image(path, cv2.IMREAD_GRAYSCALE) > 0 if path.is_file() else None


def _filter_mask_to_target(mask, anchor_uv):
    """Keep only the connected component matching the tracked object's 2D keypoints."""
    if mask is None or not mask.any() or anchor_uv is None:
        return mask
    uv = np.asarray(anchor_uv, dtype=float).reshape(-1, 2)
    uv = uv[np.isfinite(uv).all(axis=1)]
    if not len(uv):
        return mask
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if num <= 2:
        return mask
    h, w = mask.shape
    hits = np.zeros(num, dtype=int)
    for x, y in np.rint(uv).astype(int):
        x0, x1 = max(0, x - 4), min(w, x + 5)
        y0, y1 = max(0, y - 4), min(h, y + 5)
        if x0 < x1 and y0 < y1:
            patch_labels = labels[y0:y1, x0:x1]
            for lbl in np.unique(patch_labels[patch_labels > 0]):
                hits[lbl] += 1
    if hits.max() > 0:
        best = int(np.argmax(hits))
    else:
        center = np.median(uv, axis=0)
        dists = np.linalg.norm(centroids[1:] - center, axis=1)
        best = int(np.argmin(dists)) + 1
    return labels == best


def _mad_keep(distance, k, min_tol):
    median = np.median(distance)
    mad = np.median(np.abs(distance - median))
    return distance <= median + max(min_tol, k * 1.4826 * mad)


class StereoObjectLifterEngine:
    @staticmethod
    def sample_mask_patch_depth(u, v, depth_m, obj_mask, radius, min_pixels, min_d, max_d):
        if not np.isfinite([u, v]).all():
            return None
        height, width = depth_m.shape
        x, y = np.rint([u, v]).astype(int)
        if not (0 <= x < width and 0 <= y < height):
            return None
        patch = np.s_[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
        depth = depth_m[patch]
        keep = obj_mask[patch].astype(bool) & (depth >= min_d) & (depth <= max_d)
        return float(np.median(depth[keep])) if np.count_nonzero(keep) >= min_pixels else None

    @staticmethod
    def lift_tracks_multiframe(tracks_all, vis_all, depth_paths_or_arrays, mask_paths_or_arrays,
                               poses_c2w, Ks, indices, cfg):
        """Return fused world points and diagnostics; all inputs are indexed by window position."""
        tracks = np.asarray(tracks_all)
        visibility = np.asarray(vis_all).reshape(tracks.shape[:2])
        keypoint_samples = [[] for _ in range(tracks.shape[1])]
        frame_counts = []
        for i in indices:
            mask = _mask_at(mask_paths_or_arrays[i])
            if mask is None or not mask.any():
                continue
            source = depth_paths_or_arrays[i]
            depth = source if isinstance(source, np.ndarray) else read_depth(source)
            if mask.shape != depth.shape:
                raise ValueError(f"Object mask and stereo depth size differ at window frame {i}")
            valid = (depth >= cfg["min_valid_depth_m"]) & (depth <= cfg["max_depth_m"])
            frame_counts.append((int(np.count_nonzero(valid & mask)), int(np.count_nonzero(mask))))
            c2w, K = np.asarray(poses_c2w[i]), np.asarray(Ks[i])
            w2c = np.linalg.inv(c2w)
            for keypoint in np.flatnonzero(visibility[i] > 0):
                uv = tracks[i, keypoint]
                z = StereoObjectLifterEngine.sample_mask_patch_depth(
                    *uv, depth, mask, cfg["kpt_patch_radius_px"], cfg["kpt_min_patch_pixels"],
                    cfg["min_valid_depth_m"], cfg["max_depth_m"],
                )
                if z is not None:
                    xyz = transform_points(c2w, unproject(uv, z, K))
                    keypoint_samples[keypoint].append((i, uv, xyz, K, w2c))

        points, point_diagnostics, per_frame = [], [], {}
        for keypoint, samples in enumerate(keypoint_samples):
            if not samples:
                continue
            xyz = np.stack([s[2] for s in samples])
            center = np.median(xyz, axis=0)
            distance = np.linalg.norm(xyz - center, axis=1)
            keep = _mad_keep(distance, cfg["mad_outlier_k"], cfg["mad_min_tol_m"])
            inliers = xyz[keep]
            center = np.median(inliers, axis=0)
            filtered = [s for s, selected in zip(samples, keep) if selected]
            if cfg.get("enable_joint_ba", True) and len(inliers) > 1:
                uv = np.stack([s[1] for s in filtered])
                Ks_i = np.stack([s[3] for s in filtered])
                poses = np.stack([s[4] for s in filtered])

                def residual(point):
                    camera = poses[:, :3, :3] @ point + poses[:, :3, 3]
                    projected = np.einsum("nij,nj->ni", Ks_i, camera)
                    error_2d = projected[:, :2] / np.maximum(projected[:, 2:], 1e-6) - uv
                    error_3d = (point - inliers) * cfg.get("ba_depth_weight", 80.0)
                    return np.concatenate((error_2d.ravel(), error_3d.ravel()))

                result = least_squares(residual, center, loss="huber",
                                       f_scale=cfg.get("ba_f_scale_px", 3.0), max_nfev=50)
                if result.success and np.all(poses[:, 2, :3] @ result.x + poses[:, 2, 3] > 0):
                    center = result.x
            points.append(center)
            spread = float(np.sqrt(np.mean(np.sum((inliers - center) ** 2, axis=1))))
            point_diagnostics.append({"track_id": keypoint, "spread_m": spread,
                                      "sample_count": len(samples), "inlier_count": len(inliers)})
            # Include rejected 3D samples here so systematic rotation errors remain visible in QA.
            for i, _, xyz_i, _, _ in samples:
                per_frame.setdefault(i, []).append(xyz_i - center)
        points = np.asarray(points).reshape(-1, 3)
        centers = []
        if len(points):
            fused_center = points.mean(axis=0)
            for i, offsets in sorted(per_frame.items()):
                if len(offsets) >= 3:
                    centers.append({"window_idx": int(i),
                                    "center_world": (fused_center + np.median(offsets, axis=0)).tolist(),
                                    "points_used": len(offsets)})
        valid_pixels, mask_pixels = (sum(values) for values in zip(*frame_counts)) if frame_counts else (0, 0)
        return points, {"points": point_diagnostics, "frame_centers": centers,
                        "lifted_point_count": len(points),
                        "mask_valid_depth_ratio": valid_pixels / mask_pixels if mask_pixels else None}

    @staticmethod
    def extract_dense_object_cloud(depth_m, obj_mask, K, min_d, max_d, mad_k, mad_min_tol):
        mask = np.asarray(obj_mask, dtype=np.uint8)
        inside = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8)).astype(bool)
        valid = (depth_m >= min_d) & (depth_m <= max_d)
        if np.count_nonzero(inside & valid) < 8:
            inside = mask.astype(bool)
        y, x = np.nonzero(inside & valid)
        z = depth_m[y, x]
        if not len(z):
            return np.empty((0, 3))
        deviations = np.abs(z - np.median(z))
        keep = deviations <= max(mad_min_tol, mad_k * 1.4826 * np.median(deviations))
        return unproject(np.column_stack((x[keep], y[keep])), z[keep], K)

    @staticmethod
    def fit_support_plane_from_ring(depth_m, obj_mask, exclude_mask, K, cfg):
        mask = np.asarray(obj_mask, dtype=np.uint8)
        outer = int(cfg.get("support_ring_outer_px", 61))
        inner = int(cfg.get("support_ring_inner_px", 17))
        if not outer > inner > 0:
            raise ValueError("Support ring needs outer kernel larger than inner kernel")
        ys_m, xs_m = np.nonzero(mask)
        if not len(ys_m):
            return None
        h, w = mask.shape
        pad = outer // 2 + 2
        y0, y1 = max(0, int(ys_m.min()) - pad), min(h, int(ys_m.max()) + pad + 1)
        x0, x1 = max(0, int(xs_m.min()) - pad), min(w, int(xs_m.max()) + pad + 1)
        roi_mask = mask[y0:y1, x0:x1]
        outer_mask, inner_mask = [
            cv2.dilate(roi_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
            for k in (outer, inner)
        ]
        roi_depth = depth_m[y0:y1, x0:x1]
        ring = outer_mask & ~inner_mask & (roi_depth >= cfg["min_valid_depth_m"]) & (roi_depth <= cfg["max_depth_m"])
        if exclude_mask is not None:
            ring &= ~np.asarray(exclude_mask[y0:y1, x0:x1], dtype=bool)
        ry, rx = np.nonzero(ring)
        if len(ry) < 50:
            return None
        y, x = ry + y0, rx + x0
        if len(y) > 2000:
            sample = np.linspace(0, len(y) - 1, 2000, dtype=int)
            y, x = y[sample], x[sample]
        points = unproject(np.column_stack((x, y)), depth_m[y, x], K)
        threshold = float(cfg.get("support_plane_thresh_m", 0.008))
        rng = np.random.default_rng(0)
        best = np.zeros(len(points), dtype=bool)
        for _ in range(120):
            a, b, c = points[rng.choice(len(points), 3, replace=False)]
            normal = np.cross(b - a, c - a)
            magnitude = np.linalg.norm(normal)
            if magnitude < 1e-10:
                continue
            normal /= magnitude
            keep = np.abs(points @ normal - a @ normal) <= threshold
            if np.count_nonzero(keep) > np.count_nonzero(best):
                best = keep
        if np.count_nonzero(best) < 40 or best.mean() < 0.35:
            return None
        center = points[best].mean(axis=0)
        _, singular, vh = np.linalg.svd(points[best] - center, full_matrices=False)
        if singular[1] < 1e-6:
            return None
        normal = vh[-1]
        if normal @ center > 0:
            normal = -normal
        intercept = -float(center @ normal)
        residual = np.abs(points @ normal + intercept)
        inliers = residual <= threshold
        if np.count_nonzero(inliers) < 40 or inliers.mean() < 0.35:
            return None
        return {"support_normal_cam": normal.tolist(), "support_intercept_m": intercept,
                "plane_residual_m": float(np.median(residual[inliers])),
                "inlier_ratio": float(inliers.mean())}

    @staticmethod
    def estimate_volumetric_center(depth_m, obj_mask, surface_pts, surface_center_cam, K, exclude_mask, cfg):
        from inference.stereo import _visible_short_axis_width

        center = np.asarray(surface_center_cam, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all() or np.linalg.norm(center) <= 1e-6:
            return center, {"method": "surface_fallback", "fallback_reason": "invalid_center"}
        ray = center / np.linalg.norm(center)
        points = StereoObjectLifterEngine.extract_dense_object_cloud(
            depth_m, obj_mask, K, cfg["min_valid_depth_m"], cfg["max_depth_m"],
            cfg["mad_outlier_k"], cfg["mad_min_tol_m"],
        )
        if len(points) < 8:
            points = np.asarray(surface_pts).reshape(-1, 3)
            points = points[np.isfinite(points).all(axis=1)]
        width = _visible_short_axis_width(points, center, ray)
        info = {"w_min_m": width, "method": "surface_fallback", "offset_cam_m": [0.0] * 3}
        if width < 0.008:
            return center, {**info, "fallback_reason": "degenerate_extent"}

        plane = StereoObjectLifterEngine.fit_support_plane_from_ring(depth_m, obj_mask, exclude_mask, K, cfg)
        shift = float(np.clip(0.40 * width, 0, 0.025))
        offset = shift * ray
        info.update(method="bbox_ray_fallback", ray_shift_m=shift, fallback_reason="insufficient_plane_inliers")
        if plane is not None:
            normal = np.asarray(plane["support_normal_cam"])
            intercept = plane["support_intercept_m"]
            top = float(np.percentile(points @ normal + intercept, 85))
            visible = float(center @ normal + intercept)
            ray_normal = float(ray @ normal)
            info.update(plane, h_top_m=top, h_vis_m=visible)
            if plane["plane_residual_m"] > 0.006 or -ray_normal < 0.25:
                info["fallback_reason"] = "poor_support_plane_quality"
            elif not (max(0.30 * width, 0.010) <= top <= 2 * width and visible > 0.004):
                info["fallback_reason"] = "support_height_out_of_range"
            else:
                target = max(0.5 * top, 0.008)
                down = float(np.clip(visible - target, 0, 0.035))
                offset = -down * normal
                horizontal = ray - ray_normal * normal
                if np.linalg.norm(horizontal) > 1e-4:
                    offset += min(0.20 * top, 0.010) * horizontal / np.linalg.norm(horizontal)
                info.pop("fallback_reason")
                info.pop("ray_shift_m")
                info.update(method="local_support_half_top", h_target_m=target, down_shift_m=down)
        info["offset_cam_m"] = offset.tolist()
        return center + offset, info

    @staticmethod
    def estimate_object_pose(pts_c0, is_anchor, anchor_center_cam, pose_method, crop_img,
                             support_normal=None, volumetric_center=None, cfg=None, dense_points_cam=None):
        return estimate_pose(pose_method, PoseEstimationInput(
            points_cam=np.asarray(pts_c0),
            is_anchor=is_anchor,
            anchor_center_cam=anchor_center_cam,
            dense_points_cam=dense_points_cam,
            support_normal_cam=support_normal,
            volumetric_center_cam=volumetric_center,
            crop_img=crop_img,
            cfg={} if cfg is None else cfg,
        ))


class StereoObjectLifterManager:
    def __init__(self):
        self.session = None
        self.result = None

    def process(self, image_path, cfg_path, frame_idx, all_image_paths, mps_path):
        from utils.utils_io import load_cfg

        session = Path(mps_path).resolve()
        if self.result is None or self.session != session:
            self.result = None
            self.cfg = load_cfg(cfg_path)
            self.result = self._lift(session, [Path(p) for p in all_image_paths])
            self.session = session
        image = self._draw(image_path)
        if frame_idx == len(all_image_paths) - 1:
            write_image(session / "preprocess" / "camtriangulator_vis.png", image)
        return image

    @staticmethod
    def _exclusion_mask(image_path, key, mask):
        exclude = np.zeros_like(mask)
        for path in [*image_path.parent.glob("mask_obj*.png"), image_path.with_name("mask_arm.png")]:
            if path.name != f"mask_{key}.png":
                other_mask = _mask_at(path)
                if other_mask is not None:
                    exclude |= other_mask
        return exclude

    @staticmethod
    def _frame_anchor_uv(frame_idx, tracks, visibility, center_world, poses, Ks):
        if tracks is not None and visibility is not None:
            vis = np.asarray(visibility[frame_idx]).reshape(-1) > 0
            if np.any(vis):
                return np.asarray(tracks[frame_idx], dtype=float)[vis]
        if center_world is not None:
            cam_pt = transform_points(np.linalg.inv(poses[frame_idx]), np.asarray(center_world, dtype=float))
            if cam_pt[2] > 1e-3:
                return project(cam_pt, Ks[frame_idx])[None, :]
        return None

    def _support_normal(self, engine, key, ref, frames, images, masks, depths, poses, Ks, w2c0,
                        tracks=None, visibility=None, center_world=None):
        available = [row["window_idx"] for row in frames]
        sampled = np.linspace(0, len(available) - 1, min(len(available), 5), dtype=int)
        indices = sorted({ref, *(available[i] for i in sampled)})
        estimates, normals = [], []
        for i in indices:
            mask = _filter_mask_to_target(
                _mask_at(masks[i]),
                self._frame_anchor_uv(i, tracks, visibility, center_world, poses, Ks),
            )
            if mask is None or not mask.any():
                continue
            plane = engine.fit_support_plane_from_ring(
                read_depth(depths[i]), mask, self._exclusion_mask(images[i], key, mask), Ks[i], self.cfg,
            )
            if plane is None:
                continue
            normal = (w2c0 @ poses[i])[:3, :3] @ plane["support_normal_cam"]
            normals.append(normal)
            estimates.append({"window_idx": i, **plane})
        if not normals:
            return None, None
        residuals = np.array([e["plane_residual_m"] for e in estimates], dtype=float)
        best_idx = int(np.argmin(residuals))
        ref_normal = normals[best_idx]
        aligned = np.array([-n if n @ ref_normal < 0 else n for n in normals], dtype=float)
        keep = residuals <= max(0.002, 2.5 * float(residuals[best_idx]))
        selected = aligned[keep] if np.any(keep) else aligned
        normal = np.median(selected, axis=0)
        normal /= np.linalg.norm(normal)
        return normal, {"support_normal_cam0": normal.tolist(), "estimates": estimates}

    def _dense_cloud(self, engine, ref, masks, depths, poses, Ks, w2c0,
                     tracks=None, visibility=None, center_world=None):
        cfg = self.cfg
        frame_count = min(len(masks), max(1, int(cfg.get("dense_cloud_frames", 5))))
        indices = np.linspace(0, len(masks) - 1, frame_count, dtype=int)
        if ref not in indices:
            indices[np.argmin(np.abs(indices - ref))] = ref

        clouds = []
        for i in indices:
            mask = _filter_mask_to_target(
                _mask_at(masks[i]),
                self._frame_anchor_uv(i, tracks, visibility, center_world, poses, Ks),
            )
            if mask is None or not mask.any():
                continue
            points = engine.extract_dense_object_cloud(
                read_depth(depths[i]), mask, Ks[i], cfg["min_valid_depth_m"], cfg["max_depth_m"],
                cfg["mad_outlier_k"], cfg["mad_min_tol_m"],
            )
            if len(points):
                clouds.append(transform_points(w2c0 @ poses[i], points))
        if not clouds:
            return np.empty((0, 3))

        cloud = np.concatenate(clouds)
        distance = np.linalg.norm(cloud - np.median(cloud, axis=0), axis=1)
        cloud = cloud[_mad_keep(distance, cfg["mad_outlier_k"], cfg["mad_min_tol_m"])]
        max_points = int(cfg.get("dense_cloud_max_points", 4000))
        if len(cloud) > max_points:
            cloud = cloud[np.linspace(0, len(cloud) - 1, max_points, dtype=int)]
        return cloud

    def _lift(self, session, images):
        if not images:
            raise ValueError("Object lifting needs a non-empty object-centric window")
        cfg = self.cfg
        prep = session / "preprocess"
        cotracker = read_json(prep / "cotracker_results.json")
        keys = sorted(k for k in cotracker if k.startswith("obj"))
        if not keys:
            raise ValueError("No CoTracker object tracks to lift")
        camera = [read_json(p.with_name("aria_cam_rgb.json")) for p in images]
        poses, Ks = (np.asarray([cam[key] for cam in camera]) for key in ("c2w", "k"))
        w2c0 = np.linalg.inv(poses[0])
        depths = [p.with_name("depth_stereo.png") for p in images]
        result = {"cam0_c2w": poses[0].tolist(), "objects": {}}
        diag = {"anchor_key": keys[0], "object_centric_indices": [cam["idx"] for cam in camera], "objects": {}}
        anchor_center = None
        engine = StereoObjectLifterEngine()
        for key in keys:
            print(f"║ [StereoObjectLifter] Lifting {key} across the object-centric window")
            track = cotracker[key]
            tracks = np.asarray(track["tracks"][:len(images)], dtype=float)
            visibility = np.asarray(track["visibility"][:len(images)])
            if len(tracks) != len(images) or len(visibility) != len(images):
                raise ValueError(f"CoTracker output for {key} does not cover the object-centric window")
            indices = sorted(set(range(0, len(images), max(1, int(cfg.step)))) | {len(images) - 1})
            masks = [p.with_name(f"mask_{key}.png") for p in images]
            points_w, info = engine.lift_tracks_multiframe(tracks, visibility, depths, masks, poses, Ks, indices, cfg)
            if len(points_w) < 3 or np.linalg.matrix_rank(points_w - points_w.mean(axis=0), tol=1e-6) < 2:
                raise ValueError(f"{key} has fewer than three non-collinear stereo points")
            points_c0 = transform_points(w2c0, points_w)
            info["frame_centers"] = [
                {**row, "idx": camera[row["window_idx"]]["idx"]} for row in info["frame_centers"]
            ]
            method = resolve_pose_method(cfg.get("pose_method"), key)
            is_anchor = key == keys[0]
            # Prefer the lifting frame with most observed track points for local geometry and VLM crops.
            ref = max(info["frame_centers"], key=lambda row: row["points_used"], default={"window_idx": 0})["window_idx"]
            crop, normal_c0, volume_c0, dense_c0 = None, None, None, None
            ref_to_c0 = w2c0 @ poses[ref]
            if method == "vlm":
                from preprocess.OrientAnything import get_crop_from_2d_kpts

                # get_crop_from_2d_kpts expects BGR (OpenCV) and converts to RGB internally.
                image = read_image(images[ref])
                uv = tracks[ref][visibility[ref].reshape(-1) > 0]
                if not len(uv):
                    raise ValueError(f"No visible keypoints available for the VLM crop of {key}")
                crop = get_crop_from_2d_kpts(image, uv)

            center_world = points_w.mean(axis=0)
            if method != "vlm" and (cfg.get("use_support_plane_normal", False) or method == "support_plane_dense"):
                normal_c0, info["support_plane"] = self._support_normal(
                    engine, key, ref, info["frame_centers"], images, masks, depths, poses, Ks, w2c0,
                    tracks=tracks, visibility=visibility, center_world=center_world,
                )
            if method == "support_plane_dense":
                dense_c0 = self._dense_cloud(
                    engine, ref, masks, depths, poses, Ks, w2c0,
                    tracks=tracks, visibility=visibility, center_world=center_world,
                )
            if cfg.get("use_volumetric_center", False):
                mask = _filter_mask_to_target(
                    _mask_at(masks[ref]),
                    self._frame_anchor_uv(ref, tracks, visibility, center_world, poses, Ks),
                )
                if mask is not None and mask.any():
                    points_ref = transform_points(np.linalg.inv(poses[ref]), points_w)
                    center, volume = engine.estimate_volumetric_center(
                        read_depth(depths[ref]), mask, points_ref, points_ref.mean(axis=0),
                        Ks[ref], self._exclusion_mask(images[ref], key, mask), cfg,
                    )
                    volume_c0 = transform_points(ref_to_c0, center)
                    info["volumetric_center"] = volume
            if method == "vlm":
                # VLM angles are expressed in the camera that captured the crop.
                c0_to_ref = np.linalg.inv(ref_to_c0)
                anchor_ref = None if is_anchor else transform_points(c0_to_ref, anchor_center)
                volume_ref = None if volume_c0 is None else transform_points(c0_to_ref, volume_c0)
                pose_ref, pose_info = engine.estimate_object_pose(
                    transform_points(c0_to_ref, points_c0), is_anchor, anchor_ref, method, crop,
                    volumetric_center=volume_ref, cfg=cfg,
                )
                pose = ref_to_c0 @ pose_ref
                if "center_offset_cam_m" in pose_info:
                    pose_info["center_offset_cam_m"] = (pose[:3, 3] - points_c0.mean(axis=0)).tolist()
            else:
                pose, pose_info = engine.estimate_object_pose(
                    points_c0, is_anchor, anchor_center, method, crop, normal_c0, volume_c0, cfg,
                    dense_points_cam=dense_c0,
                )
            if is_anchor:
                anchor_center = pose[:3, 3].copy()
            if not np.isfinite(pose).all() or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-5):
                raise ValueError(f"Invalid object pose for {key}")
            result["objects"][key] = {
                "points_3d_world": points_w.tolist(), "points_3d_cam0": points_c0.tolist(),
                "object_to_cam0_matrix": pose.tolist(), "info": pose_info,
            }
            diag["objects"][key] = {**info, **pose_info}
        self._export_ply(prep / "camtriangulator_vis.ply", result["objects"])
        write_json(prep / "camtriangulator_results.json", result)
        write_json(prep / "stereo_object_diagnostics.json", diag)
        return result

    def _export_ply(self, path, objects):
        import open3d as o3d

        mesh = o3d.geometry.TriangleMesh()
        axes = np.eye(3)
        for obj in objects.values():
            pose = np.asarray(obj["object_to_cam0_matrix"])
            for point in obj["points_3d_cam0"]:
                sphere = o3d.geometry.TriangleMesh.create_sphere(radius=self.cfg.point_radius_m, resolution=8)
                mesh += sphere.translate(point).paint_uniform_color([0.2, 0.8, 0.4])
            for axis, color in enumerate(axes):
                length, radius = self.cfg.axes_len_m, self.cfg.line_radius_m
                arrow = o3d.geometry.TriangleMesh.create_arrow(
                    cylinder_radius=radius, cone_radius=2.5 * radius,
                    cylinder_height=0.8 * length, cone_height=0.2 * length,
                )
                orientation, _ = Rotation.align_vectors(pose[:3, axis][None], axes[2][None])
                arrow.rotate(orientation.as_matrix(), center=(0, 0, 0))
                mesh += arrow.translate(pose[:3, 3]).paint_uniform_color(color)
        if not o3d.io.write_triangle_mesh(str(path), mesh):
            raise OSError(f"Could not save stereo object PLY: {path}")

    def _draw(self, path):
        path = Path(path)
        image = read_image(path)
        camera = read_json(path.with_name("aria_cam_rgb.json"))
        w2c = np.linalg.inv(camera["c2w"])
        c02c = w2c @ np.asarray(self.result["cam0_c2w"])
        K = camera["k"]

        def pixel(point):
            if point[2] < 1e-3:
                return None
            uv = project(point, K)
            return tuple(np.rint(np.clip(uv, -100000, 100000)).astype(int))

        for key, obj in self.result["objects"].items():
            for point in transform_points(w2c, obj["points_3d_world"]):
                uv = pixel(point)
                if uv is not None:
                    cv2.circle(image, uv, 4, (0, 255, 0), -1, cv2.LINE_AA)
            pose = c02c @ np.asarray(obj["object_to_cam0_matrix"])
            origin = pixel(pose[:3, 3])
            if origin is None:
                continue
            cv2.putText(image, key, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            for axis, color in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0))):
                tip = pixel(pose[:3, 3] + self.cfg.axes_len_m * pose[:3, axis])
                if tip is not None:
                    cv2.arrowedLine(image, origin, tip, color, 2, cv2.LINE_AA, tipLength=0.2)
        return image


_MANAGER = StereoObjectLifterManager()


def reset_stereo_object_lifter():
    global _MANAGER
    _MANAGER = StereoObjectLifterManager()


def run_stereo_object_lifter(image_path, cfg_path, frame_idx, all_image_paths=None, mps_path=None):
    return _MANAGER.process(image_path, cfg_path, frame_idx, all_image_paths, mps_path)
