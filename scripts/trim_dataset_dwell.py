#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create a non-destructive dwell-trimmed copy of a preprocessed HumanEgo dataset.

Removes redundant low-motion dwell frames after grasp closure (and optionally
after gripper release) using distance/rotation-based thinning so that:
  - trajectories remain smooth with bounded single-step pose increments,
  - initial post-grasp wrist settling frames are preserved,
  - terminal ``is_finished`` frames are never dropped,
  - kept frames are renumbered contiguously (00000..N-1) with updated
    ``metadata.idx`` while image paths continue referencing the original PNGs
    (zero image duplication, original dataset untouched).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _rot_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    dR = R1.T @ R2
    cos_val = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _load_session_frames(
    all_data_dir: Path,
    hand_key: str,
    side: str,
) -> Tuple[List[str], List[dict], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frame_dirs = sorted(
        d
        for d in os.listdir(all_data_dir)
        if d.isdigit() and (all_data_dir / d / "training_data.json").is_file()
    )
    n = len(frame_dirs)
    docs: List[dict] = []
    pos = np.full((n, 3), np.nan, dtype=np.float64)
    rot = np.zeros((n, 3, 3), dtype=np.float64)
    grip = np.full(n, np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    finished = np.zeros(n, dtype=bool)

    for i, fn in enumerate(frame_dirs):
        with (all_data_dir / fn / "training_data.json").open("r", encoding="utf-8") as f:
            d = json.load(f)
        docs.append(d)
        finished[i] = float(d.get("metadata", {}).get("is_finished", 0.0)) > 0.5
        hands = d.get("entities", {}).get(hand_key) or {}
        h = hands.get(side)
        if not h:
            continue
        T_ref_w = np.array(d["metadata"]["world_transforms"]["virtual_static_anchor"], dtype=np.float64)
        T_w2ref = np.linalg.inv(T_ref_w)
        T_h_ref = T_w2ref @ np.array(h["T_hand_to_world"], dtype=np.float64)
        pos[i] = T_h_ref[:3, 3]
        rot[i] = T_h_ref[:3, :3]
        grip[i] = float(h.get("grasp", 0.0))
        valid[i] = True

    return frame_dirs, docs, pos, rot, grip, valid, finished


def _detect_grasp_transitions(
    grip: np.ndarray,
    valid: np.ndarray,
    min_gap: int = 15,
) -> Tuple[List[int], List[int]]:
    closed = (grip > 0.5) & valid
    closes: List[int] = []
    opens: List[int] = []
    for i in range(1, len(grip)):
        if closed[i] and not closed[i - 1]:
            if not closes or i - closes[-1] > min_gap:
                closes.append(i)
        if (not closed[i]) and closed[i - 1] and valid[i]:
            if not opens or i - opens[-1] > min_gap:
                opens.append(i)
    return closes, opens


def _compute_keep_mask(
    pos: np.ndarray,
    rot: np.ndarray,
    grip: np.ndarray,
    valid: np.ndarray,
    finished: np.ndarray,
    *,
    trim_post_grasp: bool,
    trim_post_release: bool,
    grasp_keep_initial: int,
    release_keep_initial: int,
    pos_thresh_mm: float,
    rot_thresh_deg: float,
    lift_target_mm: float,
    retract_target_mm: float,
    max_search_frames: int,
    protect_tail_frames: int,
) -> Tuple[np.ndarray, List[dict], List[dict]]:
    n = len(pos)
    keep = np.ones(n, dtype=bool)
    protected_from = max(0, n - protect_tail_frames)
    closes, opens = _detect_grasp_transitions(grip, valid)

    grasp_logs: List[dict] = []
    release_logs: List[dict] = []

    if trim_post_grasp:
        for gi, tc in enumerate(closes):
            if not valid[tc]:
                continue
            z0 = pos[tc, 2]
            t_end = min(n, tc + max_search_frames)
            for to in opens:
                if to > tc:
                    t_end = min(t_end, to)
                    break
            tl2: Optional[int] = None
            for t in range(tc + 1, t_end):
                if valid[t] and (z0 - pos[t, 2]) * 1000.0 >= lift_target_mm:
                    tl2 = t
                    break
            if tl2 is None or tl2 - tc <= grasp_keep_initial + 2:
                continue

            kept_window = [tc]
            last = tc
            for t in range(tc + 1, tl2):
                if (
                    t <= tc + grasp_keep_initial
                    or t >= tl2 - 2
                    or t >= protected_from
                    or finished[t]
                    or not valid[t]
                ):
                    kept_window.append(t)
                    if valid[t]:
                        last = t
                    continue
                dp = float(np.linalg.norm(pos[t] - pos[last]) * 1000.0)
                dr = _rot_deg(rot[last], rot[t])
                if dp >= pos_thresh_mm or dr >= rot_thresh_deg:
                    kept_window.append(t)
                    last = t
                else:
                    keep[t] = False

            kept_window.append(tl2)
            step_dps = [
                float(np.linalg.norm(pos[kept_window[i]] - pos[kept_window[i - 1]]) * 1000.0)
                for i in range(1, len(kept_window))
                if valid[kept_window[i]] and valid[kept_window[i - 1]]
            ]
            step_drs = [
                _rot_deg(rot[kept_window[i - 1]], rot[kept_window[i]])
                for i in range(1, len(kept_window))
                if valid[kept_window[i]] and valid[kept_window[i - 1]]
            ]
            old_len = tl2 - tc
            new_len = len(kept_window) - 1
            grasp_logs.append(
                {
                    "grasp_index": gi,
                    "tc": int(tc),
                    "tl2": int(tl2),
                    "old_frames": int(old_len),
                    "new_frames": int(new_len),
                    "removed_frames": int(old_len - new_len),
                    "max_step_dp_mm": round(max(step_dps), 3) if step_dps else 0.0,
                    "max_step_dr_deg": round(max(step_drs), 3) if step_drs else 0.0,
                }
            )

    if trim_post_release:
        for oi, to in enumerate(opens):
            if not valid[to]:
                continue
            p0 = pos[to]
            t_end = min(n, to + max_search_frames)
            for tc in closes:
                if tc > to:
                    t_end = min(t_end, tc)
                    break
            t_ret: Optional[int] = None
            for t in range(to + 1, t_end):
                if valid[t] and float(np.linalg.norm(pos[t] - p0) * 1000.0) >= retract_target_mm:
                    t_ret = t
                    break
            if t_ret is None or t_ret - to <= release_keep_initial + 2:
                continue

            kept_window = [to]
            last = to
            for t in range(to + 1, t_ret):
                if (
                    t <= to + release_keep_initial
                    or t >= t_ret - 2
                    or t >= protected_from
                    or finished[t]
                    or not valid[t]
                ):
                    kept_window.append(t)
                    if valid[t]:
                        last = t
                    continue
                dp = float(np.linalg.norm(pos[t] - pos[last]) * 1000.0)
                dr = _rot_deg(rot[last], rot[t])
                if dp >= pos_thresh_mm or dr >= rot_thresh_deg:
                    kept_window.append(t)
                    last = t
                else:
                    keep[t] = False

            kept_window.append(t_ret)
            step_dps = [
                float(np.linalg.norm(pos[kept_window[i]] - pos[kept_window[i - 1]]) * 1000.0)
                for i in range(1, len(kept_window))
                if valid[kept_window[i]] and valid[kept_window[i - 1]]
            ]
            step_drs = [
                _rot_deg(rot[kept_window[i - 1]], rot[kept_window[i]])
                for i in range(1, len(kept_window))
                if valid[kept_window[i]] and valid[kept_window[i - 1]]
            ]
            old_len = t_ret - to
            new_len = len(kept_window) - 1
            release_logs.append(
                {
                    "release_index": oi,
                    "to": int(to),
                    "t_ret": int(t_ret),
                    "old_frames": int(old_len),
                    "new_frames": int(new_len),
                    "removed_frames": int(old_len - new_len),
                    "max_step_dp_mm": round(max(step_dps), 3) if step_dps else 0.0,
                    "max_step_dr_deg": round(max(step_drs), 3) if step_drs else 0.0,
                }
            )

    return keep, grasp_logs, release_logs


def trim_dataset(args: argparse.Namespace) -> Dict:
    src_dir = Path(args.src_dir).resolve()
    dst_dir = Path(args.dst_dir).resolve()
    if src_dir == dst_dir:
        raise ValueError("--dst_dir must be different from --src_dir to preserve the original dataset")
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {src_dir}")

    sessions = sorted(p for p in src_dir.iterdir() if p.is_dir() and (p / "preprocess" / "all_data").is_dir())
    if not sessions:
        raise RuntimeError(f"No preprocessed sessions found under {src_dir}")

    if dst_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Destination already exists (pass --overwrite to replace): {dst_dir}")
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    total_orig = 0
    total_kept = 0
    all_grasp_logs: List[dict] = []
    all_release_logs: List[dict] = []
    session_reports: List[dict] = []

    for sdir in sessions:
        all_data_src = sdir / "preprocess" / "all_data"
        frame_dirs, docs, pos, rot, grip, valid, finished = _load_session_frames(
            all_data_src, args.hand_key, args.side
        )
        keep, grasp_logs, release_logs = _compute_keep_mask(
            pos,
            rot,
            grip,
            valid,
            finished,
            trim_post_grasp=not args.no_post_grasp,
            trim_post_release=not args.no_post_release,
            grasp_keep_initial=args.grasp_keep_initial,
            release_keep_initial=args.release_keep_initial,
            pos_thresh_mm=args.pos_thresh_mm,
            rot_thresh_deg=args.rot_thresh_deg,
            lift_target_mm=args.lift_target_mm,
            retract_target_mm=args.retract_target_mm,
            max_search_frames=args.max_search_frames,
            protect_tail_frames=args.protect_tail_frames,
        )

        dst_all_data = dst_dir / sdir.name / "preprocess" / "all_data"
        dst_all_data.mkdir(parents=True, exist_ok=True)

        kept_indices = [i for i, flag in enumerate(keep) if flag]
        for new_idx, old_i in enumerate(kept_indices):
            doc = docs[old_i]
            # Preserve original image paths; update idx to match the new contiguous sequence.
            if isinstance(doc.get("metadata"), dict):
                doc["metadata"]["orig_idx"] = doc["metadata"].get("idx", int(frame_dirs[old_i]))
                doc["metadata"]["idx"] = new_idx
            out_frame_dir = dst_all_data / f"{new_idx:05d}"
            out_frame_dir.mkdir(parents=True, exist_ok=True)
            src_frame_dir = all_data_src / frame_dirs[old_i]
            # Symlink key image files so evaluators reading frame_dir/rgb.png directly also work with zero duplication.
            for img_name in ("rgb.png", "rgb_WoArm_WArmObjKpts.png"):
                src_img = src_frame_dir / img_name
                dst_img = out_frame_dir / img_name
                if src_img.is_file() and not dst_img.exists():
                    os.symlink(src_img, dst_img)
            with (out_frame_dir / "training_data.json").open("w", encoding="utf-8") as f:
                json.dump(doc, f)

        n_orig = len(frame_dirs)
        n_kept = len(kept_indices)
        total_orig += n_orig
        total_kept += n_kept
        all_grasp_logs.extend(grasp_logs)
        all_release_logs.extend(release_logs)
        session_reports.append(
            {
                "session": sdir.name,
                "orig_frames": n_orig,
                "kept_frames": n_kept,
                "removed_frames": n_orig - n_kept,
                "grasps_trimmed": len(grasp_logs),
                "releases_trimmed": len(release_logs),
                "grasp_events": grasp_logs,
                "release_events": release_logs,
            }
        )

    def _summarize(events: List[dict]) -> dict:
        if not events:
            return {"count": 0}
        old_f = [e["old_frames"] for e in events]
        new_f = [e["new_frames"] for e in events]
        rm_f = [e["removed_frames"] for e in events]
        dp = [e["max_step_dp_mm"] for e in events]
        dr = [e["max_step_dr_deg"] for e in events]
        return {
            "count": len(events),
            "old_frames_median": float(np.median(old_f)),
            "old_frames_p75": float(np.percentile(old_f, 75)),
            "old_frames_p90": float(np.percentile(old_f, 90)),
            "new_frames_median": float(np.median(new_f)),
            "new_frames_p75": float(np.percentile(new_f, 75)),
            "new_frames_p90": float(np.percentile(new_f, 90)),
            "removed_total": int(sum(rm_f)),
            "max_step_dp_mm_median": float(np.median(dp)),
            "max_step_dp_mm_max": float(np.max(dp)),
            "max_step_dr_deg_median": float(np.median(dr)),
            "max_step_dr_deg_max": float(np.max(dr)),
        }

    report = {
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "config": vars(args),
        "sessions": len(sessions),
        "total_orig_frames": total_orig,
        "total_kept_frames": total_kept,
        "total_removed_frames": total_orig - total_kept,
        "removed_ratio": round((total_orig - total_kept) / max(1, total_orig), 4),
        "post_grasp_summary": _summarize(all_grasp_logs),
        "post_release_summary": _summarize(all_release_logs),
        "per_session": session_reports,
    }
    report_path = dst_dir.parent / f"{dst_dir.name}_trim_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Trimmed {len(sessions)} sessions: {total_orig} -> {total_kept} frames "
          f"(removed {total_orig - total_kept}, {report['removed_ratio'] * 100:.2f}%)")
    print("Post-grasp summary:  ", json.dumps(report["post_grasp_summary"]))
    print("Post-release summary:", json.dumps(report["post_release_summary"]))
    print(f"Report written to: {report_path}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src_dir", type=str, required=True, help="Source preprocessed source_type directory")
    parser.add_argument("--dst_dir", type=str, required=True, help="Destination trimmed source_type directory")
    parser.add_argument("--hand_key", type=str, default="hands_hamer", help="Hand entity key in training_data.json")
    parser.add_argument("--side", type=str, default="right", help="Hand side to analyze")
    parser.add_argument("--no_post_grasp", action="store_true", help="Disable post-grasp dwell thinning")
    parser.add_argument("--no_post_release", action="store_true", help="Disable post-release dwell thinning")
    parser.add_argument("--grasp_keep_initial", type=int, default=6, help="Frames to keep verbatim after grasp close")
    parser.add_argument("--release_keep_initial", type=int, default=4, help="Frames to keep verbatim after grasp open")
    parser.add_argument("--pos_thresh_mm", type=float, default=2.0, help="Min translation delta (mm) to keep a frame")
    parser.add_argument("--rot_thresh_deg", type=float, default=1.5, help="Min rotation delta (deg) to keep a frame")
    parser.add_argument("--lift_target_mm", type=float, default=20.0, help="Vertical lift threshold ending post-grasp dwell")
    parser.add_argument("--retract_target_mm", type=float, default=20.0, help="Retract distance threshold ending post-release dwell")
    parser.add_argument("--max_search_frames", type=int, default=220, help="Max forward horizon to search for lift/retract")
    parser.add_argument("--protect_tail_frames", type=int, default=10, help="Keep the last N frames of every episode verbatim")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite destination directory if it exists")
    return parser.parse_args()


if __name__ == "__main__":
    trim_dataset(parse_args())
