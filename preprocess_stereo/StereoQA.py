"""Summarize binocular quality and downstream geometry in a single report."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ._common import frame_dir, median_or_none, read_json, write_json


def _hand_summary(hands_diag, total_frames):
    rows = hands_diag.get("frames", [])
    sides = {}
    anchored_frames = set()
    for side, calibration in hands_diag.get("scale_calibration", {}).items():
        observations = [(row["idx"], row["hands"][side]) for row in rows if side in row["hands"]]
        lookup = dict(observations)
        anchored = {idx for idx, obs in observations if obs["mode"].startswith("stereo_depth")}
        anchored_frames.update(anchored)
        accelerations = []
        for idx, obs in observations:
            if idx - 1 in lookup and idx + 1 in lookup:
                accelerations.append(abs(lookup[idx - 1]["midpoint_z_m"] - 2 * obs["midpoint_z_m"]
                                         + lookup[idx + 1]["midpoint_z_m"]))
        sides[side] = {
            "scale_star": calibration["scale_star"], "scale_calibration": calibration,
            "observed_frames": len(observations), "stereo_anchored_frames": len(anchored),
            "stereo_anchored_frame_ratio": len(anchored) / total_frames if total_frames else None,
            "stereo_anchored_observation_ratio": len(anchored) / len(observations) if observations else None,
            "median_reproj_err_px": median_or_none(obs["reproj_err_px"] for _, obs in observations),
            "median_depth_err_m": median_or_none(obs["depth_err_m"] for _, obs in observations),
            "median_abs_z_second_difference_m": median_or_none(accelerations),
        }
    return {"stereo_anchored_frame_ratio": len(anchored_frames) / total_frames if total_frames else None,
            "sides": sides}


def _grasp_contact(session, anchor, threshold):
    previous = {}
    onsets = []
    frame_root = session / "preprocess" / "all_data"
    for path in sorted(frame_root.glob("*/training_data.json"), key=lambda p: int(p.parent.name)):
        idx = int(path.parent.name)
        entities = read_json(path)["entities"]
        objects = entities["objects"]
        for side, hand in entities["hands"].items():
            active = hand["grasp"] > 0.5
            # An onset must be observed between consecutive usable samples.
            if active and previous.get(side) == (idx - 1, False):
                midpoint = np.asarray(hand["T_hand_to_world"])[:3, 3]
                candidates = [(float(np.linalg.norm(midpoint - np.asarray(obj["T_obj_to_world"])[:3, 3])), key)
                              for key, obj in objects.items() if key != anchor]
                if candidates:
                    distance, key = min(candidates)
                    onsets.append({"idx": idx, "hand": side, "object": key,
                                   "distance_m": distance, "within_threshold": distance <= threshold})
            previous[side] = (idx, active)
    return {"threshold_m": threshold, "onsets": onsets,
            "median_distance_m": median_or_none(row["distance_m"] for row in onsets)}


def _head_rotation_drift(session, centers, cfg):
    result = {"samples": len(centers), "status": "insufficient_samples"}
    if len(centers) < 4:
        return result
    rotations = np.asarray([
        np.asarray(read_json(frame_dir(session, row["idx"]) / "aria_cam_rgb.json")["d2w"])[:3, :3]
        for row in centers
    ])
    positions = np.asarray([row["center_world"] for row in centers])
    turns = np.degrees(Rotation.from_matrix(rotations @ rotations[0].T).magnitude())
    threshold = float(cfg.get("head_rotation_min_deg", 5.0))
    fraction = float(cfg.get("head_rotation_top_fraction", 0.25))
    eligible = np.flatnonzero(turns >= threshold)
    if not len(eligible):
        return {**result, "status": "insufficient_rotation", "max_rotation_deg": float(turns.max())}
    ranked = eligible[np.argsort(turns[eligible])]
    top = ranked[-max(1, int(np.ceil(len(centers) * fraction))):]
    low = turns <= np.median(turns)
    center_ref = np.median(positions[low], axis=0)
    drift = np.linalg.norm(positions - center_ref, axis=1)
    corr = float(np.corrcoef(turns, drift)[0, 1]) if np.std(drift) > 1e-10 else None

    # A constant device-frame offset predicts a world shift R(t) * delta.
    # Fit the centered displacement and report observability separately from its residual.
    design = (rotations - rotations.mean(axis=0)).reshape(-1, 3)
    offset, _, rank, _ = np.linalg.lstsq(design, (positions - positions.mean(axis=0)).ravel(), rcond=1e-6)
    residual_positions = positions - rotations @ offset
    residual = np.linalg.norm(residual_positions - np.median(residual_positions[low], axis=0), axis=1)
    median_drift = float(np.median(drift[top]))
    return {"status": "measured", "samples": len(centers), "max_rotation_deg": float(turns.max()),
            "rotation_drift_correlation": corr, "high_rotation_indices": [centers[i]["idx"] for i in top],
            "high_rotation_median_drift_m": median_drift,
            "high_rotation_median_residual_m": float(np.median(residual[top])),
            "offset_model_rank": int(rank), "fitted_device_offset_m": offset.tolist() if rank == 3 else None,
            "drift_warning": median_drift > cfg.get("head_rotation_drift_warn_m", 0.03)}


def generate_stereo_qa_report(session, rig_info, depth_stats, hands_diag, object_diag, qa_cfg):
    session = Path(session)
    anchor = object_diag.get("anchor_key")
    objects = {}
    for key, obj in object_diag.get("objects", {}).items():
        spread = [p["spread_m"] for p in obj["points"] if p["inlier_count"] >= 2]
        objects[key] = {
            "median_spread_m": median_or_none(spread), "point_spread_m": obj["points"],
            "lifted_point_count": obj["lifted_point_count"], "pose_method": obj["pose_method"],
            "mask_valid_depth_ratio": obj["mask_valid_depth_ratio"],
            "center_offset_cam_m": obj.get("center_offset_cam_m"),
            "support_plane": obj.get("support_plane"),
        }
    calibration = {key: rig_info.get(key) for key in
                   ("baseline_m", "epipolar_median_px", "epipolar_p90_px", "epipolar_ok", "epipolar_matches")}
    epipolar = calibration["epipolar_median_px"]
    if epipolar is not None:
        calibration["epipolar_ok"] = epipolar <= qa_cfg.get("epipolar_warn_threshold_px", 1.5)
    report = {
        "calibration": calibration,
        "depth": {key: depth_stats.get(key) for key in
                  ("backend", "requested_backend", "mean_valid_ratio", "median_depth_m", "p10_depth_m", "p90_depth_m")},
        "hands": _hand_summary(hands_diag, len(depth_stats.get("frames", []))),
        "objects": objects,
        "grasp_contact": _grasp_contact(session, anchor, qa_cfg.get("grasp_contact_warn_m", 0.20)),
        "head_offset_rotation_drift": {"anchor_key": anchor, **_head_rotation_drift(
            session, object_diag.get("objects", {}).get(anchor, {}).get("frame_centers", []), qa_cfg,
        )},
    }
    write_json(session / "preprocess" / "stereo_qa_report.json", report)
    print("║ [StereoQA] Wrote stereo_qa_report.json")
    return report
