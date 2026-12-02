"""Shape a local grasp window in a camera-frame policy chunk."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R


def _smoothstep(u):
    return u * u * (3.0 - 2.0 * u)


def assist_grasp_chunk(raw, grasp, target_pos_cam, cfg, *, grasp_threshold=0.5, target_rot_cam=None):
    """Return the shaped poses, aligned probabilities, and window metadata.

    Poses contain position and a rotation vector. The optional target rotation is
    a camera-frame rotation matrix. The caller checks the current grasp state.
    """
    n = len(raw)
    probabilities = np.asarray(grasp).reshape(-1)
    hits = np.flatnonzero(probabilities[:n] >= grasp_threshold)
    if not hits.size:
        return raw, grasp, None
    close_idx = int(hits[0])
    close_pos = np.asarray(raw[close_idx][:3], dtype=float)
    delta = np.asarray(target_pos_cam, dtype=float) - close_pos
    dist = float(np.linalg.norm(delta))
    if not np.isfinite(dist) or dist > float(cfg.get("trigger_distance_m", 0.25)):
        return raw, grasp, None

    correction = float(cfg.get("position_gain", 1.0)) * delta
    correction_norm = np.linalg.norm(correction)
    max_correction = float(cfg.get("max_correction_m", 0.22))
    if correction_norm > max_correction:
        correction *= max_correction / correction_norm

    poses = np.asarray(raw, dtype=float)
    assisted = poses.copy()
    target_rot = None if target_rot_cam is None else R.from_matrix(target_rot_cam)
    ramp_steps = max(0, int(cfg.get("approach_ramp_steps", 16)))
    ramp_start = max(0, close_idx - ramp_steps)
    if ramp_start < close_idx:
        approach = slice(ramp_start, close_idx)
        span = close_idx - ramp_start
        weights = _smoothstep(np.arange(span) / span)[:, None]
        assisted[approach, :3] += weights * correction
        if target_rot is not None and span > 1:
            rotating = slice(ramp_start + 1, close_idx)
            rotations = R.from_rotvec(poses[rotating, 3:])
            residual = (rotations.inv() * target_rot).as_rotvec()
            # Scale the shortest relative rotation, equivalent to Slerp.
            assisted[rotating, 3:] = (rotations * R.from_rotvec(weights[1:] * residual)).as_rotvec()

    hold_end = min(n, close_idx + max(1, int(cfg.get("hold_steps", 10))))
    assisted[close_idx:hold_end, :3] = close_pos + correction
    assisted[close_idx:hold_end, 3:] = poses[close_idx, 3:] if target_rot is None else target_rot.as_rotvec()

    release_steps = max(0, int(cfg.get("release_ramp_steps", 12)))
    release_count = min(release_steps, n - hold_end)
    release_end = hold_end + release_count
    if release_count:
        last_hold = hold_end - 1
        release = slice(hold_end, release_end)
        progress = np.arange(1, release_count + 1) / (release_steps + 1)
        weights = (1.0 - _smoothstep(progress))[:, None]
        pos_residual = assisted[last_hold, :3] - poses[last_hold, :3]
        assisted[release, :3] += weights * pos_residual
        rot_residual = (R.from_rotvec(poses[last_hold, 3:]).inv()
                        * R.from_rotvec(assisted[last_hold, 3:])).as_rotvec()
        rotations = R.from_rotvec(poses[release, 3:])
        assisted[release, 3:] = (rotations * R.from_rotvec(weights * rot_residual)).as_rotvec()

    # By definition, no probability before the first hit meets the threshold.
    probabilities = probabilities.copy()
    probabilities[close_idx:hold_end] = 1.0
    return list(assisted), probabilities, {
        "close_idx": close_idx,
        "hold_end": hold_end,
        "release_end": release_end,
        "dist_m": dist,
        "correction_cam_m": correction.tolist(),
    }
