"""Camera-frame grasp shaping and step-aligned gripper control."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R, Slerp

from humanego_sim.chunk_grasp_assist import assist_grasp_chunk
from humanego_sim.controller import SimController


def test_shapes_only_the_grasp_window_and_aligns_closure():
    poses = np.zeros((17, 6))
    poses[:, 0] = np.linspace(0.0, 0.16, len(poses))
    poses[:, 2] = 0.14
    poses[:, 4] = np.linspace(0.0, 0.8, len(poses))
    grasp = np.full(len(poses), 0.2)
    grasp[7] = 0.62
    target_pos = np.array([0.07, 0.0, 0.02])
    target_rot = R.from_euler("xyz", [45, 0, 130], degrees=True)
    cfg = {"approach_ramp_steps": 4, "hold_steps": 3, "release_ramp_steps": 3}

    shaped, aligned, info = assist_grasp_chunk(
        list(poses), grasp, target_pos, cfg, grasp_threshold=0.62, target_rot_cam=target_rot.as_matrix(),
    )

    shaped = np.asarray(shaped)
    assert (info["close_idx"], info["hold_end"], info["release_end"]) == (7, 10, 13)
    np.testing.assert_array_equal(shaped[:4], poses[:4])
    np.testing.assert_array_equal(shaped[13:], poses[13:])
    np.testing.assert_array_equal(aligned[:7], grasp[:7])
    np.testing.assert_array_equal(aligned[7:10], np.ones(3))
    np.testing.assert_array_equal(aligned[10:], grasp[10:])
    assert grasp[7] == 0.62

    ramp_weights = np.array([0.0, 0.15625, 0.5, 0.84375])
    expected_pos = poses[3:7, :3] + ramp_weights[:, None] * (target_pos - poses[7, :3])
    np.testing.assert_allclose(shaped[3:7, :3], expected_pos, atol=1e-12)
    for k, weight in enumerate(ramp_weights, start=3):
        slerp = Slerp([0, 1], R.from_rotvec([poses[k, 3:], target_rot.as_rotvec()]))
        np.testing.assert_allclose(R.from_rotvec(shaped[k, 3:]).as_matrix(), slerp(weight).as_matrix(), atol=1e-12)
    np.testing.assert_allclose(shaped[7:10, :3], np.tile(target_pos, (3, 1)), atol=1e-12)
    np.testing.assert_allclose(shaped[7:10, 3:], np.tile(target_rot.as_rotvec(), (3, 1)), atol=1e-12)

    release_weights = ramp_weights[:0:-1]
    expected_pos = poses[10:13, :3] + release_weights[:, None] * (target_pos - poses[9, :3])
    np.testing.assert_allclose(shaped[10:13, :3], expected_pos, atol=1e-12)
    hold_residual = (R.from_rotvec(poses[9, 3:]).inv() * target_rot).as_rotvec()
    for k, weight in enumerate(release_weights, start=10):
        expected_rot = R.from_rotvec(poses[k, 3:]) * R.from_rotvec(weight * hold_residual)
        np.testing.assert_allclose(R.from_rotvec(shaped[k, 3:]).as_matrix(), expected_rot.as_matrix(), atol=1e-12)


@pytest.mark.parametrize("distance, probability", [(0.26, 0.9), (np.nan, 0.9), (0.1, 0.2)])
def test_skips_distant_invalid_or_unrequested_grasps(distance, probability):
    poses = [np.zeros(6) for _ in range(3)]
    grasp = np.array([0.1, probability, 0.1])
    shaped, aligned, info = assist_grasp_chunk(poses, grasp, [0, 0, distance], {})
    assert shaped is poses
    assert aligned is grasp
    assert info is None


def test_clips_correction_and_truncates_release_to_available_steps():
    poses = np.zeros((5, 6))
    poses[:, 3] = np.linspace(0.0, 0.4, len(poses))
    cfg = {"position_gain": 2.0, "max_correction_m": 0.1, "hold_steps": 2, "release_ramp_steps": 3}
    shaped, _, info = assist_grasp_chunk(list(poses), [0, 0, 1, 0, 0], [0, 0, 0.2], cfg)
    shaped = np.asarray(shaped)
    assert info["hold_end"] == 4
    np.testing.assert_allclose(shaped[2:4, 2], [0.1, 0.1])
    np.testing.assert_allclose(shaped[2:4, 3], [0.2, 0.2])
    assert shaped[4, 2] == pytest.approx(0.84375 * 0.1)
    assert shaped[4, 3] == pytest.approx(0.4 - 0.84375 * 0.1)


def test_chunk_orientation_mirrors_left_arm_in_world_frame():
    rpy = [180, 0, 180]
    ctl = SimController({}, {"grasp_assist": {"mode": "chunk", "orientation_world_rpy_deg": rpy}})
    np.testing.assert_allclose(ctl.ga_orientation_world["right"], R.from_euler("xyz", rpy, degrees=True).as_matrix())
    expected = R.from_euler("xyz", [180, 0, 0], degrees=True).as_matrix()
    np.testing.assert_allclose(ctl.ga_orientation_world["left"], expected, atol=1e-12)


class MeasuredArm:
    def __init__(self):
        self.pose = np.zeros(6)
        self.closed = False
        self.commands = []

    def get_p_in_cam(self):
        return self.pose.copy()

    def move_p_in_cam(self, cmd, **kwargs):
        self.commands.append(cmd.copy())
        return True

    def gripper_cmd_closed(self):
        return self.closed

    def close_gripper(self, goal_time):
        self.closed = True

    def open_gripper(self, goal_time):
        self.closed = False


def test_indexed_closure_waits_for_measured_arrival_and_keeps_ema(monkeypatch):
    arm = MeasuredArm()
    ctl = SimController({"right": arm}, {
        "look_ahead_offset": 0, "should_grasp_method": "at_idx", "alpha": 0.5, "use_safety_cage": False,
        "grasp_assist": {"enabled": True, "mode": "chunk", "close_dist_tol": 0.015, "close_rot_tol_deg": 12,
                         "orientation_world_rpy_deg": [0, 0, 90]},
    })
    monkeypatch.setattr(ctl, "_skill", lambda *args: pytest.fail("chunk mode invoked the grasp skill"))
    Tcw = np.eye(4)
    Tcw[:3, :3] = R.from_euler("z", 30, degrees=True).as_matrix()
    Tcw[:3, 3] = [0.4, -0.25, 0.06]
    ctl.set_geometry("right", {"c": Tcw[:3, 3].tolist()}, Tcw)
    aligned_rotation = R.from_euler("z", 60, degrees=True).as_rotvec()
    poses = np.zeros((7, 6))
    poses[:, 2] = [0.05, 0.03, 0, 0, 0, 0.1, 0.2]
    poses[:, 3:] = aligned_rotation
    ctl.update_target({"right": list(poses)}, {"right": np.array([0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.1])})

    arm.pose[3:] = aligned_rotation
    ctl.tick()
    assert not arm.closed
    ctl.tick()
    assert not arm.closed
    assert arm.commands[-1][2] == pytest.approx(0.04)

    arm.pose[2] = 0.016
    ctl.tick()
    assert not arm.closed
    arm.pose[:] = 0
    ctl.tick()
    assert not arm.closed
    arm.pose[3:] = aligned_rotation
    ctl.tick()
    assert arm.closed

    arm.pose[2] = 0.1
    ctl.tick()
    assert arm.closed
    ctl.tick()
    assert not arm.closed
    assert ctl.gs["right"]["state"] == "free"


def test_repeated_assisted_replans_do_not_postpone_the_closure_window():
    arm = MeasuredArm()
    ctl = SimController({"right": arm}, {
        "look_ahead_offset": 2, "step_stride": 2, "should_grasp_method": "at_idx",
        "grasp_assist": {"enabled": True, "mode": "chunk", "close_dist_tol": 0.015},
    })
    ctl.set_geometry("right", {"c": [0, 0, 0]}, np.eye(4))
    poses = [np.zeros(6) for _ in range(14)]
    grasp = np.r_[np.zeros(8), np.ones(4), np.zeros(2)]
    for idx in (2, 4, 6, 8, 10, 12):
        ctl.update_target({"right": poses}, {"right": grasp}, grasp_windows={"right": (8, 14)})
        ctl.tick()
        assert ctl.traj_idx["right"] == idx + 2
        assert arm.closed == (8 <= idx < 12)

    ctl.tick()
    assert ctl.traj_idx["right"] == 4
    assert not arm.closed


def test_lookahead_beyond_hold_starts_at_closure_and_advances_on_replans():
    arm = MeasuredArm()
    arm.pose[2] = 0.1
    ga = {"enabled": True, "mode": "chunk", "close_dist_tol": 0.015, "hold_steps": 12}
    ctl = SimController({"right": arm}, {
        "look_ahead_offset": 24, "step_stride": 2, "should_grasp_method": "at_idx",
        "use_safety_cage": False, "grasp_assist": ga,
    })
    ctl.set_geometry("right", {"c": [0, 0, 0]}, np.eye(4))
    raw = [arm.pose.copy() for _ in range(40)]
    grasp = np.r_[np.zeros(7), np.ones(33)]
    poses, aligned, info = assist_grasp_chunk(raw, grasp, np.zeros(3), ga)
    assert (info["close_idx"], info["hold_end"]) == (7, 19)
    assert poses[24][2] > 0
    windows = {"right": (info["close_idx"], info["release_end"])}

    for idx in (7, 9, 11):
        ctl.update_target({"right": poses}, {"right": aligned}, grasp_windows=windows)
        ctl.tick()
        assert ctl.traj_idx["right"] == idx + 2
        assert arm.commands[-1][2] == pytest.approx(0.0)
        assert not arm.closed

    arm.pose[2] = 0.01
    ctl.tick()
    assert ctl.traj_idx["right"] == 15
    assert arm.closed

    ctl.tick()
    assert ctl.traj_idx["right"] == 26
    assert arm.closed
