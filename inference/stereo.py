"""Rectified metric stereo; measurements always use the original RGB pair."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .config import InferenceConfig
from .data_types import StereoFrame


@dataclass(frozen=True)
class StereoDepthResult:
    disparity_px: np.ndarray
    depth_m: np.ndarray
    valid_mask: np.ndarray


class StereoDepthEstimator:
    def __init__(self, config: InferenceConfig):
        self.K = np.asarray(config.intrinsics["left"]["K"], np.float64)
        right_K = np.asarray(config.intrinsics["right"]["K"], np.float64)
        transform = np.asarray(config.extrinsics["T_left_from_right"], np.float64)
        if not np.allclose(transform[:3, :3], np.eye(3), atol=1e-5):
            raise ValueError("Rectified stereo requires parallel optical axes")
        if transform[0, 3] <= 0 or not np.allclose(transform[1:3, 3], 0, atol=1e-6):
            raise ValueError(
                "Right optical origin must lie on positive left X (metres)"
            )
        if not np.allclose(self.K, right_K, atol=1e-5):
            raise ValueError(
                "SGBM contract requires matching rectified left/right intrinsics"
            )
        self.P_left = self.K @ np.eye(4)[:3]
        self.P_right = right_K @ np.linalg.inv(transform)[:3]
        self.focal_baseline = -self.P_right[0, 3]
        opts = config.perception.get("stereo", {})
        self.min_depth, self.max_depth = opts.get("depth_range_m", [0.15, 2.5])
        self.lr_threshold = float(opts.get("lr_threshold_px", 1.0))
        self.left = self._matcher(0)
        self.right = self._matcher(-128)

    @staticmethod
    def _matcher(min_disparity):
        return cv2.StereoSGBM_create(
            minDisparity=min_disparity,
            numDisparities=128,
            blockSize=5,
            P1=8 * 25,
            P2=32 * 25,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=2,
            preFilterCap=31,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def estimate(self, frame: StereoFrame) -> StereoDepthResult:
        left = cv2.cvtColor(frame.left_rgb, cv2.COLOR_RGB2GRAY)
        right = cv2.cvtColor(frame.right_rgb, cv2.COLOR_RGB2GRAY)
        disparity = self.left.compute(left, right).astype(np.float32) / 16
        reverse = self.right.compute(right, left).astype(np.float32) / 16
        yy, xx = np.indices(disparity.shape)
        xr = np.rint(xx - disparity).astype(int)
        in_bounds = (xr >= 0) & (xr < left.shape[1])
        reverse_sample = reverse[yy, np.clip(xr, 0, left.shape[1] - 1)]
        valid = in_bounds & (disparity > 0) & (reverse_sample > -129)
        valid &= np.abs(disparity + reverse_sample) <= self.lr_threshold
        depth = self.focal_baseline / np.maximum(disparity, 1e-6)
        valid &= (depth >= self.min_depth) & (depth <= self.max_depth)
        depth[~valid] = np.nan
        return StereoDepthResult(disparity, depth.astype(np.float32), valid)

    def points_from_mask(
        self, depth: StereoDepthResult, mask: np.ndarray
    ) -> np.ndarray:
        """Sample the training selector's ordered inner contour, retaining valid depths."""
        from box import Box
        from preprocess.KptsSelector import KeypointsSelectorEngine

        # Reuse the training algorithm without a per-request configuration file.
        selector = KeypointsSelectorEngine.__new__(KeypointsSelectorEngine)
        selector.cfg = Box(
            dict(
                kpts_patch_close=True,
                kpts_close_kernel=7,
                kpts_patch_erode=True,
                kpts_erode_kernel=5,
                kpts_erode_iters=1,
                kpts_use_inner_edge=True,
                kpts_edge_erode_kernel=5,
                kpts_min_edge_pixels=50,
                kpts_n_bands=10,
            )
        )
        pixels = selector.select_points((mask > 0).astype(np.uint8) * 255)
        points = []
        for x, y in pixels:
            ys, xs = slice(max(0, y - 2), y + 3), slice(max(0, x - 2), x + 3)
            good = depth.valid_mask[ys, xs] & mask[ys, xs].astype(bool)
            values = depth.depth_m[ys, xs][good]
            if len(values) < 3:
                continue
            z = float(np.median(values))
            points.append(
                [
                    (x - self.K[0, 2]) * z / self.K[0, 0],
                    (y - self.K[1, 2]) * z / self.K[1, 1],
                    z,
                ]
            )
        points = np.asarray(points, np.float64).reshape(-1, 3)
        if len(points):
            z = points[:, 2]
            median = np.median(z)
            mad = np.median(np.abs(z - median))
            points = points[np.abs(z - median) <= max(3 * 1.4826 * mad, 0.01)]
        return points

    def dense_points_from_mask(
        self,
        depth: StereoDepthResult,
        mask: np.ndarray,
        max_points: int = 4000,
    ) -> np.ndarray:
        """Unproject valid eroded interior mask depth pixels with MAD outlier filtering."""
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return np.empty((0, 3), dtype=np.float64)
        mask_u8 = mask.astype(np.uint8)
        valid = depth.valid_mask & np.isfinite(depth.depth_m)
        interior = valid & cv2.erode(mask_u8, np.ones((3, 3), np.uint8)).astype(bool)
        if np.count_nonzero(interior) < 8:
            interior = valid & mask
        y, x = np.nonzero(interior)
        if len(y) < 8:
            return np.empty((0, 3), dtype=np.float64)
        z = depth.depth_m[y, x].astype(np.float64)
        median = np.median(z)
        mad = np.median(np.abs(z - median))
        # Match the depth outlier threshold used by the contour selector.
        keep = np.abs(z - median) <= max(3 * 1.4826 * mad, 0.01)
        x, y, z = x[keep], y[keep], z[keep]
        if max_points and len(z) > max_points:
            indices = np.linspace(0, len(z) - 1, int(max_points), dtype=int)
            x, y, z = x[indices], y[indices], z[indices]
        return self._unproject(x, y, z)

    def _ring_points(
        self,
        depth: StereoDepthResult,
        mask: np.ndarray,
        exclude_mask: np.ndarray | None = None,
        outer_px: int = 61,
        inner_px: int = 17,
    ) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        ys_m, xs_m = np.nonzero(mask)
        if not len(ys_m):
            return np.empty((0, 3), dtype=np.float64)
        h, w = mask.shape
        pad = outer_px // 2 + 2
        y0, y1 = max(0, int(ys_m.min()) - pad), min(h, int(ys_m.max()) + pad + 1)
        x0, x1 = max(0, int(xs_m.min()) - pad), min(w, int(xs_m.max()) + pad + 1)
        roi_mask = mask[y0:y1, x0:x1]
        mask_u8 = roi_mask.astype(np.uint8)
        outer = cv2.dilate(
            mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outer_px, outer_px))
        )
        inner = cv2.dilate(
            mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inner_px, inner_px))
        )
        valid = depth.valid_mask[y0:y1, x0:x1] & np.isfinite(depth.depth_m[y0:y1, x0:x1])
        ring = valid & (outer > 0) & (inner == 0) & ~roi_mask
        if exclude_mask is not None:
            ring &= ~np.asarray(exclude_mask[y0:y1, x0:x1], dtype=bool)
        ry, rx = np.nonzero(ring)
        if not len(ry):
            return np.empty((0, 3), dtype=np.float64)
        y, x = ry + y0, rx + x0
        if len(y) > 2000:
            indices = np.linspace(0, len(y) - 1, 2000, dtype=int)
            y, x = y[indices], x[indices]
        return self._unproject(x, y, depth.depth_m[y, x].astype(np.float64))

    def fit_support_plane(
        self,
        depth: StereoDepthResult,
        mask: np.ndarray,
        exclude_mask: np.ndarray | None = None,
        surface_center_cam: np.ndarray | None = None,
    ) -> dict[str, Any] | None:
        """Fit a local tabletop support plane around an object mask."""
        ring_pts = self._ring_points(depth, mask, exclude_mask=exclude_mask)
        if len(ring_pts) < 50:
            return None
        threshold = 0.008
        plane = _fit_support_plane(ring_pts, threshold)
        if plane is None:
            return None
        normal, intercept = plane
        ref = (
            np.asarray(surface_center_cam, dtype=np.float64)
            if surface_center_cam is not None
            else ring_pts.mean(axis=0)
        )
        if ref.shape == (3,) and np.isfinite(ref).all() and normal @ -ref < 0:
            normal, intercept = -normal, -intercept
        residuals = np.abs(ring_pts @ normal + intercept)
        inliers = residuals[residuals <= threshold]
        inlier_ratio = len(inliers) / len(ring_pts)
        if len(inliers) < 40 or inlier_ratio < 0.35:
            return None
        median_residual = float(np.median(inliers))
        if median_residual > 0.006:
            return None
        return {
            "support_normal_cam": normal.tolist(),
            "support_intercept_m": float(intercept),
            "plane_residual_m": median_residual,
            "inlier_ratio": float(inlier_ratio),
        }

    def estimate_volume_center(
        self,
        depth: StereoDepthResult,
        mask: np.ndarray,
        surface_points: np.ndarray,
        surface_center_cam: np.ndarray,
        exclude_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Estimate a grasp center from a local support plane or the viewing ray."""
        p_vis = np.asarray(surface_center_cam, dtype=np.float64)
        if p_vis.shape != (3,) or not np.isfinite(p_vis).all():
            return p_vis, {"method": "surface_fallback", "reason": "invalid_center"}
        distance = np.linalg.norm(p_vis)
        if not np.isfinite(distance) or distance <= 1e-6:
            return p_vis, {"method": "surface_fallback", "reason": "invalid_center"}
        r_hat = p_vis / distance

        mask = np.asarray(mask, dtype=bool)
        obj_pts = self.dense_points_from_mask(depth, mask, max_points=0)
        if len(obj_pts) < 8:
            obj_pts = np.asarray(surface_points, dtype=np.float64).reshape(-1, 3)
            obj_pts = obj_pts[np.isfinite(obj_pts).all(axis=1)]

        w_min_m = _visible_short_axis_width(obj_pts, p_vis, r_hat)
        if w_min_m < 0.008:
            return p_vis.copy(), {
                "method": "surface_fallback",
                "fallback_reason": "degenerate_extent",
                "w_min_m": w_min_m,
                "offset_cam_m": [0.0, 0.0, 0.0],
            }

        ring_pts = self._ring_points(depth, mask, exclude_mask=exclude_mask)
        offset_cam, info = _support_center_offset(
            ring_pts, obj_pts, p_vis, r_hat, w_min_m
        )
        if offset_cam is None:
            ray_shift = float(np.clip(0.40 * w_min_m, 0.0, 0.025))
            offset_cam = ray_shift * r_hat
            info.update(method="bbox_ray_fallback", ray_shift_m=ray_shift)
        info.update(w_min_m=w_min_m, offset_cam_m=offset_cam.tolist())
        return p_vis + offset_cam, info

    def _unproject(self, x, y, z):
        return np.column_stack(
            (
                (x - self.K[0, 2]) * z / self.K[0, 0],
                (y - self.K[1, 2]) * z / self.K[1, 1],
                z,
            )
        )


def _visible_short_axis_width(points, p_vis, r_hat):
    if len(points) < 3:
        return 0.0
    offsets = points - p_vis
    projected = offsets - (offsets @ r_hat)[:, None] * r_hat
    u_hat = np.cross(r_hat, np.eye(3)[np.argmin(np.abs(r_hat))])
    u_hat /= np.linalg.norm(u_hat)
    v_hat = np.cross(r_hat, u_hat)
    uv = projected @ np.column_stack((u_hat, v_hat))
    uv -= uv.mean(axis=0)
    _, eigenvectors = np.linalg.eigh(uv.T @ uv)
    low, high = np.percentile(uv @ eigenvectors[:, 0], [5, 95])
    return float(high - low)


def _fit_support_plane(points, threshold):
    rng = np.random.default_rng(0)
    best_inliers = None
    best_count = 0
    for _ in range(120):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length <= 1e-10:
            continue
        normal /= length
        inliers = np.abs(points @ normal - a @ normal) <= threshold
        count = np.count_nonzero(inliers)
        if count > best_count:
            best_inliers, best_count = inliers, count
    if best_count < 40:
        return None

    inlier_points = points[best_inliers]
    center = inlier_points.mean(axis=0)
    _, _, vh = np.linalg.svd(inlier_points - center, full_matrices=False)
    normal = vh[-1]
    return normal, -float(center @ normal)


def _support_center_offset(ring_pts, obj_pts, p_vis, r_hat, w_min_m):
    if len(ring_pts) < 50:
        return None, {"fallback_reason": "insufficient_ring_points"}
    threshold = 0.008
    plane = _fit_support_plane(ring_pts, threshold)
    if plane is None:
        return None, {"fallback_reason": "insufficient_plane_inliers"}
    normal, intercept = plane
    if normal @ -p_vis < 0:
        normal, intercept = -normal, -intercept

    residuals = np.abs(ring_pts @ normal + intercept)
    inliers = residuals[residuals <= threshold]
    inlier_ratio = len(inliers) / len(ring_pts)
    if len(inliers) < 40 or inlier_ratio < 0.35:
        return None, {"fallback_reason": "insufficient_plane_inliers"}
    median_residual = float(np.median(inliers))
    normal_component = float(r_hat @ normal)
    if median_residual > 0.006 or -normal_component < 0.25:
        return None, {"fallback_reason": "poor_support_plane_quality"}

    h_top = float(np.percentile(obj_pts @ normal + intercept, 85))
    h_vis = float(p_vis @ normal + intercept)
    if not (
        0.30 * w_min_m <= h_top <= 2.0 * w_min_m and h_top >= 0.010 and h_vis > 0.004
    ):
        return None, {"fallback_reason": "support_height_out_of_range", "h_top_m": h_top}

    h_target = max(0.5 * h_top, 0.008)
    down_shift = float(np.clip(h_vis - h_target, 0.0, 0.035))
    offset_cam = -down_shift * normal
    r_horiz = r_hat - normal_component * normal
    horiz_norm = np.linalg.norm(r_horiz)
    horiz_shift = 0.0
    if horiz_norm > 1e-4:
        horiz_shift = float(np.clip(0.20 * h_top, 0.0, 0.010))
        offset_cam += horiz_shift * (r_horiz / horiz_norm)
    rel = obj_pts - p_vis
    horiz = rel - (rel @ normal)[:, None] * normal
    horiz_radius_m = (
        float(np.percentile(np.linalg.norm(horiz, axis=1), 95)) if len(obj_pts) else 0.0
    )
    return offset_cam, {
        "method": "local_support_half_top",
        "h_top_m": h_top,
        "h_vis_m": h_vis,
        "h_target_m": h_target,
        "down_shift_m": down_shift,
        "horiz_shift_m": horiz_shift,
        "inlier_ratio": inlier_ratio,
        "plane_residual_m": median_residual,
        "support_normal_cam": normal.tolist(),
        "support_intercept_m": float(intercept),
        "horiz_radius_m": horiz_radius_m,
    }
