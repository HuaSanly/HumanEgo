"""Pluggable object-to-camera pose estimation shared by stereo preprocessing and inference."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import cv2
import numpy as np


@dataclass
class PoseEstimationInput:
    points_cam: np.ndarray
    is_anchor: bool = True
    anchor_center_cam: Optional[np.ndarray] = None
    dense_points_cam: Optional[np.ndarray] = None
    support_normal_cam: Optional[np.ndarray] = None
    volumetric_center_cam: Optional[np.ndarray] = None
    crop_img: Optional[Any] = None
    cfg: dict[str, Any] = field(default_factory=dict)


_ESTIMATORS: dict[str, Callable[[PoseEstimationInput], tuple[np.ndarray, dict[str, Any]]]] = {}
_CAM_RIGHT = np.array([1.0, 0.0, 0.0])
_CAM_DOWN = np.array([0.0, 1.0, 0.0])


def register_pose_method(
    name: str,
    estimator: Callable[[PoseEstimationInput], tuple[np.ndarray, dict[str, Any]]],
    *,
    overwrite: bool = False,
):
    name = name.strip().lower()
    if not name or not callable(estimator):
        raise ValueError("A pose method requires a non-empty name and a callable estimator")
    if name in _ESTIMATORS and not overwrite:
        raise ValueError(f"Pose method {name!r} is already registered")
    _ESTIMATORS[name] = estimator


def unregister_pose_method(name: str):
    del _ESTIMATORS[name.strip().lower()]


def list_pose_methods() -> tuple[str, ...]:
    return tuple(sorted(_ESTIMATORS))


def get_pose_estimator(name: str):
    name = name.strip().lower()
    if name not in _ESTIMATORS:
        available = ", ".join(list_pose_methods())
        raise ValueError(f"Unknown stereo object pose method {name!r}. Available methods: {available}")
    return _ESTIMATORS[name]


def resolve_pose_method(pose_method_cfg: Any, object_key: str, default: str = "support_plane_dense") -> str:
    if isinstance(pose_method_cfg, Mapping):
        pose_method_cfg = pose_method_cfg.get(object_key, pose_method_cfg.get("default", default))
    if pose_method_cfg is None:
        pose_method_cfg = default
    if not isinstance(pose_method_cfg, str) or not pose_method_cfg.strip():
        raise ValueError(f"pose_method for {object_key} must be a non-empty string")
    return pose_method_cfg.strip().lower()


def estimate_pose(method: str, inp: PoseEstimationInput) -> tuple[np.ndarray, dict[str, Any]]:
    name = method.strip().lower()
    transform, info = get_pose_estimator(name)(inp)
    transform = np.asarray(transform, dtype=float)
    rotation = transform[:3, :3] if transform.shape == (4, 4) else None
    if (rotation is None or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0)):
        raise ValueError(f"Pose method {name!r} must return a finite right-handed SE(3) transform")
    return transform, {**info, "pose_method": name}


def orient_normal_down_away(normal_cam: np.ndarray, center_cam: np.ndarray) -> np.ndarray:
    """Choose the normal sign using both camera down and the object viewing ray."""
    normal = normal_cam / np.linalg.norm(normal_cam)
    distance = np.linalg.norm(center_cam)
    ray = center_cam / distance if distance > 1e-6 else np.array([0.0, 0.0, 1.0])
    return -normal if normal @ (_CAM_DOWN + ray) < 0 else normal


def _finite_vector(value):
    vector = np.asarray(value, dtype=float)
    return vector if vector.shape == (3,) and np.isfinite(vector).all() else None


def _plane_projection(vector, normal):
    return vector - (vector @ normal) * normal


def _right_tangent(normal):
    right = _plane_projection(_CAM_RIGHT, normal)
    if np.linalg.norm(right) <= 1e-6:
        right = _plane_projection(_CAM_DOWN, normal)
    return right / np.linalg.norm(right)


def _context_heading(inp, center, normal):
    anchor = _finite_vector(inp.anchor_center_cam)
    if anchor is None:
        raise ValueError("anchor_center_cam must be a finite 3D point for context objects")
    heading = _plane_projection(anchor - center, normal)
    length = np.linalg.norm(heading)
    return heading / length if length > 1e-4 else _right_tangent(normal)


def _apply_volumetric_center(inp, transform, info):
    cfg = {} if inp.cfg is None else inp.cfg
    if cfg.get("use_volumetric_center", False):
        center = _finite_vector(inp.volumetric_center_cam)
        if center is not None:
            info["center_offset_cam_m"] = (center - transform[:3, 3]).tolist()
            transform[:3, 3] = center
            return True
    return False


def _apply_legacy_support_normal(inp, transform, info):
    cfg = {} if inp.cfg is None else inp.cfg
    if not cfg.get("use_support_plane_normal", False):
        return
    normal = _finite_vector(inp.support_normal_cam)
    if normal is None or np.linalg.norm(normal) <= 1e-6:
        return

    y = normal / np.linalg.norm(normal)
    # Preserve the legacy camera-down sign and PCA sign at near-zero Y.
    dot = y[1] if abs(y[1]) > 1e-3 else y @ transform[:3, 1]
    if dot < 0:
        y = -y
    if inp.is_anchor:
        heading = transform[:3, 0]
        eig = np.linalg.eigvalsh(np.cov(inp.points_cam.T))
        anisotropy = (eig[-1] - eig[-2]) / max(eig[-1], 1e-12)
        if anisotropy < cfg.get("pca_aniso_thresh", 0.08):
            heading = _CAM_RIGHT
    else:
        heading = inp.anchor_center_cam - inp.points_cam.mean(axis=0)
    x = _plane_projection(heading, y)
    if np.linalg.norm(x) <= 1e-6:
        x = _plane_projection(np.eye(3)[np.argmin(np.abs(y))], y)
    x /= np.linalg.norm(x)
    transform[:3, :3] = np.column_stack((x, y, np.cross(x, y)))
    info["support_normal_applied"] = True


def _pca1(inp, *, fixed=False):
    from preprocess.OrientAnything import estimate_frame_pca1

    transform, info = estimate_frame_pca1(inp.points_cam, inp.is_anchor, inp.anchor_center_cam)
    if fixed and not inp.is_anchor:
        center = transform[:3, 3]
        # Legacy PCA1 returns the smallest-variance eigenvector as context Y.
        y = orient_normal_down_away(transform[:3, 1], center)
        x = _context_heading(inp, center, y)
        transform[:3, :3] = np.column_stack((x, y, np.cross(x, y)))
    else:
        _apply_legacy_support_normal(inp, transform, info)
    _apply_volumetric_center(inp, transform, info)
    return transform, info


def _pca1_fixed(inp):
    return _pca1(inp, fixed=True)


def _pca2(inp):
    from preprocess.OrientAnything import estimate_frame_pca2

    transform, info = estimate_frame_pca2(inp.points_cam, inp.is_anchor, inp.anchor_center_cam)
    _apply_legacy_support_normal(inp, transform, info)
    _apply_volumetric_center(inp, transform, info)
    return transform, info


def _vlm(inp):
    from preprocess.OrientAnything import estimate_frame_vlm

    transform, info = estimate_frame_vlm(
        inp.crop_img, inp.points_cam.mean(axis=0), inp.is_anchor, inp.anchor_center_cam,
    )
    _apply_volumetric_center(inp, transform, info)
    return transform, info


def _pca(centered):
    return np.linalg.eigh((centered.T @ centered) / max(len(centered) - 1, 1))


def _anchor_heading(cloud, normal, mode, cfg):
    u = _right_tangent(normal)
    v = np.cross(normal, u)
    coords = (cloud - cloud.mean(axis=0)) @ np.column_stack((u, v))
    if mode == "pca":
        values, vectors = _pca(coords)
        anisotropy = (values[-1] - values[0]) / max(values[-1], 1e-12)
        direction = vectors[:, -1]
        threshold = cfg.get("pca_aniso_thresh", 0.15)
    else:
        if len(coords) >= 20:
            radius = np.linalg.norm(coords - np.median(coords, axis=0), axis=1)
            coords = coords[radius <= np.percentile(radius, 98)]
        _, (width, height), angle = cv2.minAreaRect(coords.astype(np.float32))
        anisotropy = abs(width - height) / max(width, height, 1e-12)
        angle = np.deg2rad(angle + (90 if height > width else 0))
        direction = np.array([np.cos(angle), np.sin(angle)])
        threshold = cfg.get("obb_aniso_thresh", 0.12)
    x = direction[0] * u + direction[1] * v if anisotropy > threshold else u
    x = _plane_projection(x, normal)
    x /= np.linalg.norm(x)
    return (-x if x @ _CAM_RIGHT < 0 else x), float(anisotropy)


def _support_plane_dense(inp):
    cfg = {} if inp.cfg is None else inp.cfg
    points = np.asarray(inp.points_cam, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("points_cam must contain finite 3D points with shape (N, 3)")
    dense = np.asarray(inp.dense_points_cam, dtype=float)
    if dense.ndim == 2 and dense.shape[1] == 3:
        dense = dense[np.isfinite(dense).all(axis=1)]
    else:
        dense = np.empty((0, 3))

    transform = np.eye(4)
    transform[:3, 3] = points.mean(axis=0)
    info = {"method": "support_plane_dense", "dense_point_count": len(dense)}
    info["volumetric_center_applied"] = _apply_volumetric_center(inp, transform, info)
    center = transform[:3, 3]

    normal = _finite_vector(inp.support_normal_cam)
    if normal is not None and np.linalg.norm(normal) > 1e-6:
        source = "support_plane"
    else:
        dense_centered = dense - dense.mean(axis=0) if len(dense) >= 16 else None
        if dense_centered is not None and np.linalg.matrix_rank(dense_centered, tol=1e-6) >= 2:
            _, vectors = _pca(dense_centered)
            source = "dense_pca_fallback"
        else:
            _, vectors = _pca(points - points.mean(axis=0))
            source = "sparse_pca_fallback"
        normal = vectors[:, 0]
    normal = orient_normal_down_away(normal, center)

    mode = str(cfg.get("inplane_heading_mode", "obb")).lower()
    if mode not in ("pca", "obb"):
        raise ValueError(f"Unknown inplane_heading_mode {mode!r}. Expected 'pca' or 'obb'")
    anisotropy = None
    if inp.is_anchor:
        cloud = dense if len(dense) >= 16 else points
        x, anisotropy = _anchor_heading(cloud, normal, mode, cfg)
        normal_axis = "z"
    else:
        x = _context_heading(inp, center, normal)
        normal_axis = str(cfg.get("context_normal_axis", "y")).lower()
    if normal_axis == "y":
        y = normal
        z = np.cross(x, y)
        z /= np.linalg.norm(z)
    elif normal_axis == "z":
        z = normal
        y = np.cross(z, x)
        y /= np.linalg.norm(y)
    else:
        raise ValueError(f"Unknown context_normal_axis {normal_axis!r}. Expected 'y' or 'z'")
    transform[:3, :3] = np.column_stack((x, y, z))
    info.update(
        normal_source=source, support_normal_applied=source == "support_plane",
        inplane_heading_mode=mode, inplane_anisotropy=anisotropy, normal_axis=normal_axis,
    )
    return transform, info


register_pose_method("pca1", _pca1)
register_pose_method("pca1_fixed", _pca1_fixed)
register_pose_method("pca2", _pca2)
register_pose_method("vlm", _vlm)
register_pose_method("support_plane_dense", _support_plane_dense)
