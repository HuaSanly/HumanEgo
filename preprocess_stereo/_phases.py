"""Aria phase adapter using an explicit one-dimensional mask boundary."""

import numpy as np


def generate_phases(generator):
    """Use the original phase operations with an explicit 1D mask boundary.

    OpenCV 5 returns a row image for a 1D morphology input. The original
    generator passes that image to 1D run-length operations unchanged.
    Keeping the orchestration here avoids patching its shared Ops class.
    """
    from preprocess.AriaPhasesOps import AriaPhasesOps as ops
    from preprocess.AriaPhasesTypes import AriaPhases, AriaPhasesFrame

    cfg = generator.cfg
    frames = generator.aria_slam.frames
    v = np.array([frame.v for frame in frames])
    w = np.array([frame.w for frame in frames])
    yaw = np.array([frame.yaw_unwrapped_deg for frame in frames])
    stop = ops.compute_stop_mask_from_vw(v, w, cfg.v_stop_thresh, cfg.w_stop_thresh,
                                         cfg.stop_hold_frames, cfg.stop_debounce_frames)
    # Explicit column input also keeps the vertical kernel on the time axis.
    stop = np.asarray(ops.close_binary_mask(stop.reshape(-1, 1), cfg.stop_debounce_frames)).reshape(-1)
    stop = ops.postprocess_stop_mask(stop, yaw, cfg.stop_min_on_frames, cfg.stop_yaw_veto_deg)
    stop = ops.apply_stop_offset(stop, cfg.stop_offset_frames)
    mode, _, stats = ops.compute_mode_from_stop_vw(stop, v, w, yaw, cfg.w_rot_thresh, cfg.v_rot_max, cfg)
    if generator.aria_hands is not None:
        mode, stats = ops.refine_manip_phases_with_hand_vel(
            mode, generator.aria_hands, getattr(cfg, "manip_clean_vel_thresh", 0.15),
            getattr(cfg, "manip_clean_wait_frames", 5), getattr(cfg, "manip_clean_manual_offset", 15))
    mode = ops.inject_finished_phase(mode, getattr(cfg, "finished_frames", 60))
    names = {0: "STOP", 1: "FORWARD", 2: "ROTATE", 3: "TRANSITION", 4: "FINISHED"}
    phases = AriaPhases(mps_path=generator.mps_path)
    phases.frames = [AriaPhasesFrame(idx=frame.idx, ts=frame.ts, mode=int(mode[i]), stop=int(stop[i]),
                                     mode_str=names[int(mode[i])], v=float(v[i]), w=float(w[i]),
                                     yaw_u_deg=float(yaw[i])) for i, frame in enumerate(frames)]
    phases.summary = {
        "total_frames": len(frames), "fps_median": generator.aria_cam.fps,
        "duration_s": (frames[-1].ts - frames[0].ts) / 1e9,
        "segment_summary_opt": ops.segment_summary_from_masks(stop, v, w, cfg.v_walk_thresh),
        "stage_window_check": ops.stage_window_check(mode, [4, 3, 2, 1, 0], True, False),
        "mode_stats_opt": stats, "hyperparams": cfg.to_dict(),
    }
    return phases
