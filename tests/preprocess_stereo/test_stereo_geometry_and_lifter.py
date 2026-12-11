"""Synthetic stereo tests. No recordings, services, or model weights are needed."""

from pathlib import Path
import struct
from types import SimpleNamespace
import zlib

import cv2
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from preprocess_stereo import PoseEstimationInput, estimate_pose, list_pose_methods, register_pose_method, resolve_pose_method
from preprocess_stereo._common import project, transform_points, unproject, write_json
from preprocess_stereo.pose_estimators import get_pose_estimator, unregister_pose_method
from preprocess_stereo.StereoDepth import SGBMStereoMatcher, decode_depth_mm, encode_depth_mm
from preprocess_stereo.StereoHaMeRHands import StereoHandSolver
from preprocess_stereo.StereoObjectLifter import StereoObjectLifterEngine, StereoObjectLifterManager
from preprocess_stereo.StereoQA import generate_stereo_qa_report
from preprocess_stereo.StereoRig import (
    StereoRig, _copy_timing_and_head, _sample_metadata, _track_metadata, _view_distortion,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = ROOT / "cfg" / "preprocess_stereo" / "base"


def _config(name):
    return yaml.safe_load((CONFIG_ROOT / f"{name}.yaml").read_bytes())


def _rig(nonparallel=True):
    size = (320, 240)
    K_l = np.array([[300, 0, 158], [0, 305, 121], [0, 0, 1]], dtype=float)
    K_r = np.array([[308, 0, 162], [0, 310, 118], [0, 0, 1]], dtype=float) if nonparallel else K_l
    right = np.eye(4)
    right[0, 3] = 0.065
    if nonparallel:
        right[:3, :3] = Rotation.from_euler("xyz", [2, -4, 1], degrees=True).as_matrix()
        right[1:3, 3] = [0.003, -0.004]
    return StereoRig(K_l, np.zeros(5), np.eye(4), K_r, np.zeros(5), right, size)


def _box(tag, payload):
    return struct.pack(">I4s", 8 + len(payload), tag) + payload


def test_distortion_boxes_and_raw_depth_presence():
    def distortion(coeff, prefix=b""):
        return _box(b"dstr", b"\x00" * 4 + prefix + b"brown\x00pinhole\x00"
                    + struct.pack("<5d", coeff, 0, 0, 0, 0))

    shared = _sample_metadata(distortion(0.1))["dstr"]
    assert _view_distortion(shared, 0) == _view_distortion(shared, 1)
    distinct = _sample_metadata(distortion(0.2, b"\x00\x01") + distortion(-0.1, b"\x00\x00"))["dstr"]
    assert _view_distortion(distinct, 0)["values"][0] == -0.1
    assert _view_distortion(distinct, 1)["values"][0] == 0.2
    ordered = _sample_metadata(distortion(0.3) + distortion(0.4))["dstr"]
    assert _view_distortion(ordered, 1)["values"][0] == 0.4

    stsd = struct.pack(">II", 0, 1) + _box(b"raw1", _box(b"rawC", b"dtmm") + _box(b"dstr", b""))
    assert _track_metadata(stsd) == {"raw1": True, "dtmm": True}


def test_rgb_timing_and_head_copy_keeps_depth_discarded(monkeypatch):
    packet = struct.pack("<7d", 0.1, 0.2, 0.3, 0, 0, 0, 1)
    checksum = zlib.adler32(packet, 0)

    def ffmpeg(command, *, capture_output):
        assert capture_output
        assert command[command.index("-discard") + 1] == "all"
        assert [command[i + 1] for i, arg in enumerate(command) if arg == "-map"] == ["0:0", "0:2", "0:2"]
        assert command.count("copy") == 2
        Path(command[-1]).write_bytes(packet * 2)
        rows = ("#tb 0: 1/90000\n#tb 1: 1/1000\n"
                f"0, 3000, 6000, 3000, 100, 0x0\n1, 30, 30, 10, 56, {checksum:#x}\n"
                f"0, 6000, 3000, 3000, 100, 0x0\n1, 40, 40, 10, 56, {checksum:#x}\n"
                "0, 9000, 9000, 3000, 100, 0x0, F=0x4\n")
        return SimpleNamespace(returncode=0, stdout=rows.encode())

    monkeypatch.setattr("preprocess_stereo.StereoRig.subprocess.run", ffmpeg)
    bases, rgb, head, poses = _copy_timing_and_head(Path("recording.mp4"), 0, 2)
    assert bases == {0: "1/90000", 1: "1/1000"}
    assert rgb == [3000, 6000]
    assert head == [30, 40]
    np.testing.assert_allclose(poses, [[0.1, 0.2, 0.3, 0, 0, 0, 1]] * 2)


def test_nonparallel_ray_z_and_sampson_error():
    rig = _rig()
    width, height = rig.resolution
    rect_z = 0.73
    # A fronto-parallel plane in the rectified eye gives constant disparity but varies in left Z.
    y, x = np.indices((height, width))
    uv = np.stack((x, y), axis=-1)
    rays = unproject(uv, 1.0, rig.k_left)
    expected = rect_z / ((rays @ rig.R1.T)[..., 2])
    original_points = unproject(uv, expected, rig.k_left)
    centered = np.s_[40:200:16, 40:280:17]
    points = original_points[centered].reshape(-1, 3)
    left_uv = project(points, rig.k_left)
    right_xyz = transform_points(rig.T_left_to_right, points)
    right_uv = project(right_xyz, rig.k_right)
    rect_l = cv2.undistortPoints(left_uv[:, None, :], rig.k_left, None, R=rig.R1, P=rig.P1)[:, 0]
    rect_r = cv2.undistortPoints(right_uv[:, None, :], rig.k_right, None, R=rig.R2, P=rig.P2)[:, 0]
    np.testing.assert_allclose(rect_l[:, 1], rect_r[:, 1], atol=1e-8)
    disparity = rect_l[:, 0] - rect_r[:, 0]
    np.testing.assert_allclose(disparity, rig.focal_baseline_px_m / rect_z, atol=1e-8)
    rect_disparity = np.full((height, width), disparity.mean(), np.float32)
    depth = rig.disparity_to_left_depth(rect_disparity, np.ones_like(rect_disparity, bool), 0.12, 2.5)
    np.testing.assert_allclose(depth[centered], expected[centered], atol=1e-4, rtol=0)
    assert np.max(rig.sampson_epipolar_error(left_uv, right_uv)) < 1e-8
    assert np.min(rig.sampson_epipolar_error(left_uv, right_uv + [0, 15])) > 5
    assert np.max(np.abs(rig.unrect_map_x[centered].ravel() - rect_l[:, 0])) < 1e-4

    void = np.ones((height, width), np.float32)
    row, column = 111, 150
    xr, yr = int(np.rint(rig.unrect_map_x[row, column])), int(np.rint(rig.unrect_map_y[row, column]))
    void[yr, xr] = 0
    assert rig.unrectify_depth_to_left(void)[row, column] == 0
    dummy = np.zeros((height, width, 3), np.uint8)
    assert [frame.shape for frame in rig.rectify_pair(dummy, dummy)] == [dummy.shape, dummy.shape]


def test_sgbm_slanted_plane_lr_occlusion_and_mm_codec():
    rng = np.random.default_rng(14)
    width, height = 480, 128
    gray = cv2.GaussianBlur(rng.integers(0, 256, (height, width), np.uint8), (3, 3), 0.5)
    y, x = np.indices(gray.shape, dtype=np.float32)
    slope, offset = 0.018, 14.0
    gt_disp = offset + slope * x
    right = cv2.remap(gray, (x + offset) / (1 - slope), y, cv2.INTER_LINEAR)
    matcher = SGBMStereoMatcher({**_config("StereoDepth")["sgbm"], "num_disparities": 64, "infer_scale": 1.0})
    left_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    disp, valid = matcher.predict_disparity(left_rgb, cv2.cvtColor(right, cv2.COLOR_GRAY2RGB))
    roi = np.s_[12:-12, 90:-90]
    assert valid[roi].mean() > 0.8
    scale = 32.0
    expected = scale / gt_disp[roi][valid[roi]]
    measured = scale / disp[roi][valid[roi]]
    assert np.median(np.abs(measured - expected)) < 0.018
    assert np.percentile(np.abs(measured - expected), 90) < 0.045

    right[30:100, 210:255] = 0
    _, occlusion_valid = matcher.predict_disparity(left_rgb, cv2.cvtColor(right, cv2.COLOR_GRAY2RGB))
    occulted = ((y > 40) & (y < 90) & (x - gt_disp > 215) & (x - gt_disp < 250))
    assert valid[occulted].mean() > 0.8
    assert occlusion_valid[occulted].mean() < 0.45
    matcher.release()

    data = np.array([[0, 0.1202, 0.5558, 5, 90, np.nan]])
    mask = np.array([[True, True, True, False, True, True]])
    encoded = encode_depth_mm(data, mask)
    np.testing.assert_array_equal(encoded, [[0, 120, 556, 0, 65535, 0]])
    decoded = decode_depth_mm(encoded)
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded, [[0, .120, .556, 0, 65.535, 0]], atol=1e-6)


def _hand_skeleton():
    joints = [[0, 0, 0]]
    for finger, x in enumerate((-0.042, -0.026, -0.005, 0.021, 0.043)):
        for joint in range(4):
            y = -0.042 - 0.017 * joint - 0.007 * (finger in (1, 2))
            joints.append([x + 0.002 * joint * (finger - 2), y, 0.004 * joint ** 2 + 0.002 * finger])
    return np.asarray(joints)


def test_hand_sequence_scale_stereo_fit_right_eye_and_fov_fallback():
    solver = StereoHandSolver()
    rig = _rig()
    cfg = _config("StereoHands")
    cfg["depth_patch_radius_px"] = 2
    rng = np.random.default_rng(32)
    mano, scale_gt = _hand_skeleton(), 1.15
    observations = []
    for i in range(21):
        orientation = Rotation.from_rotvec([0.08, -0.07 + i * 0.003, 0.035])
        truth = orientation.apply(mano * scale_gt) + [i * 0.0008, 0.04, 0.5 + i * 0.002]
        uv = project(truth, rig.k_left) + rng.normal(0, 0.12, (21, 2))
        depth = np.zeros((240, 320), dtype=np.float32)
        for (x, y), z in zip(np.rint(uv).astype(int), truth[:, 2]):
            depth[y - 2:y + 3, x - 2:x + 3] = z + rng.normal(0, 0.0008, (5, 5))
            depth[y, x] = z + 0.15
            depth[y - 2, x - 2] = 0
        z, valid, std = solver.sample_joint_depths(uv, depth, cfg)
        assert valid.sum() >= 17
        assert np.median(np.abs(z[valid] - truth[valid, 2])) < 0.0015
        # One depth observation is contaminated by a foreground surface.
        z[18] += 0.19
        observation = dict(j_rel_mano=mano, kpts_2d_left=uv, z_obs=z, z_valid=valid,
                           depth_std=std, K_left=rig.k_left)
        observations.append(observation)

    scale, stats = solver.calibrate_sequence_scale(observations, cfg)
    assert stats["status"] == "calibrated"
    assert abs(scale / scale_gt - 1) < 0.02
    right_uv = project(transform_points(rig.T_left_to_right, truth), rig.k_right)
    joints, diagnostics = solver.solve_frame_pose(
        mano, uv, z, valid, rig.k_left, scale, cfg, right_obs=right_uv, rig=rig,
    )
    assert diagnostics["mode"] == "stereo_depth_plus_right"
    assert diagnostics["num_depth_joints"] < valid.sum()
    assert np.max(np.linalg.norm(joints - truth, axis=1)) < 0.005
    assert diagnostics["reproj_err_px"] < 0.7

    target = truth + [0.001, 0, 0.001]
    mono, fallback = solver.solve_frame_pose(mano, project(target, rig.k_left), np.zeros(21),
                                             np.zeros(21, bool), rig.k_left, scale, cfg, diagnostics)
    assert fallback["mode"] == "mono_scaled_fallback"
    assert fallback["depth_err_m"] is None
    assert np.max(np.linalg.norm(mono - target, axis=1)) < 0.005
    assert abs(fallback["midpoint_z_m"] - diagnostics["midpoint_z_m"]) < 0.005


def test_enforce_midpoint_forward_orientation_fixes_180_flip():
    from preprocess.AriaHandsTypes import AriaHandData, AriaHands, AriaHandsData
    from preprocess_stereo.StereoHaMeRHands import StereoHaMeRHandsGenerator

    hands = AriaHands(mps_path="dummy")
    # Physical arm points along +Y in world frame; build a 180-deg Z-flipped pose (-X, -Y, +Z).
    flipped = np.diag([-1.0, -1.0, 1.0, 1.0])
    flipped[:3, 3] = [0.1, 0.2, 0.3]
    wrist = np.eye(4)
    wrist[:3, 3] = [0.1, 0.1, 0.3]
    h = AriaHandData(is_right=True, confidence=0.9)
    h.wrist_pose_opt_world = wrist
    h.thumb_base_opt_world = np.array([0.07, 0.18, 0.3])
    h.index_base_opt_world = np.array([0.13, 0.18, 0.3])
    h.midpoint_pose_opt_world = flipped.copy()
    h.midpoint_orientation_opt_world = flipped[:3, :3].flatten()
    h.midpoint_translation_opt_world = flipped[:3, 3].copy()
    hands.hands.append(AriaHandsData(idx=0, ts=0, hand_r=h))

    StereoHaMeRHandsGenerator.enforce_midpoint_forward_orientation(hands, dt=1.0 / 30.0)
    fixed = hands.hands[0].hand_r.midpoint_pose_opt_world
    assert np.linalg.det(fixed[:3, :3]) == pytest.approx(1.0)
    assert fixed[1, 1] == pytest.approx(1.0)
    assert fixed[0, 0] == pytest.approx(1.0)
    assert fixed[2, 2] == pytest.approx(1.0)


def _object_scene():
    K = np.array([[250, 0, 80], [0, 250, 60], [0, 0, 1]], dtype=float)
    mask = np.zeros((120, 160), dtype=bool)
    mask[38:83, 52:109] = True
    depth = np.full(mask.shape, 0.748, dtype=np.float32)
    depth[mask] = 0.70
    uv = np.array([[57, 45], [100, 45], [100, 77], [57, 77], [80, 56], [76, 68]], dtype=float)
    return K, mask, depth, uv


def test_static_camera_lifting_and_optional_pose_enhancements():
    engine = StereoObjectLifterEngine()
    cfg = _config("StereoObjectLifter")
    K, mask, depth, uv = _object_scene()
    n = 6
    noisy_depths = [depth.copy() for _ in range(n)]
    noisy_depths[3][mask] += 0.20
    points, diag = engine.lift_tracks_multiframe(
        np.tile(uv, (n, 1, 1)), np.ones((n, len(uv))), noisy_depths, [mask] * n,
        np.tile(np.eye(4), (n, 1, 1)), np.tile(K, (n, 1, 1)), range(n), cfg,
    )
    expected = unproject(uv, 0.7, K)
    np.testing.assert_allclose(points, expected, atol=0.001, rtol=0)
    assert diag["lifted_point_count"] == len(uv)
    assert all(p["spread_m"] < 0.001 and p["inlier_count"] == 5 for p in diag["points"])

    pose, info = engine.estimate_object_pose(points, True, None, "pca1", None, cfg=cfg)
    assert info["pose_method"] == "pca1"
    np.testing.assert_allclose(pose[:3, 3], expected.mean(axis=0), atol=0.001)
    assert np.linalg.det(pose[:3, :3]) == pytest.approx(1.0)

    cfg.update(use_support_plane_normal=True, use_volumetric_center=True)
    plane = engine.fit_support_plane_from_ring(depth, mask, None, K, cfg)
    assert plane is not None
    assert plane["plane_residual_m"] < 1e-5
    normal = np.asarray(plane["support_normal_cam"])
    volume, volume_info = engine.estimate_volumetric_center(depth, mask, points, pose[:3, 3], K, None, cfg)
    assert volume_info["method"] == "local_support_half_top"
    assert volume[2] == pytest.approx(0.724, abs=0.002)
    enhanced, info = engine.estimate_object_pose(points, True, None, "pca1", None, normal, volume, cfg)
    assert abs(enhanced[:3, 1] @ normal) == pytest.approx(1.0)
    np.testing.assert_allclose(enhanced[:3, :3].T @ enhanced[:3, :3], np.eye(3), atol=1e-8)
    np.testing.assert_allclose(enhanced[:3, 3], volume)
    np.testing.assert_allclose(info["center_offset_cam_m"], volume - pose[:3, 3])


def test_pose_method_registry():
    before = list_pose_methods()
    assert set(before) == {"pca1", "pca1_fixed", "pca2", "vlm", "support_plane_dense"}
    assert resolve_pose_method(" PCA2 ", "obj1") == "pca2"
    cfg = {"obj2": "PCA1_FIXED", "default": " VLM "}
    assert resolve_pose_method(cfg, "obj2") == "pca1_fixed"
    assert resolve_pose_method(cfg, "obj1") == "vlm"
    assert resolve_pose_method({}, "obj1") == "support_plane_dense"
    assert resolve_pose_method(None, "obj1", default="pca1") == "pca1"

    def custom(inp):
        pose = np.eye(4)
        pose[:3, 3] = inp.points_cam.mean(axis=0)
        return pose, {"pose_method": "ignored", "custom": True}

    inp = PoseEstimationInput(np.array([[0., 0., 1.], [2., 0., 1.]]))
    register_pose_method(" Custom ", custom)
    try:
        assert get_pose_estimator("CUSTOM") is custom
        assert "custom" in list_pose_methods()
        with pytest.raises(ValueError, match="already registered"):
            register_pose_method("custom", custom)
        pose, info = estimate_pose(" CUSTOM ", inp)
        np.testing.assert_allclose(pose[:3, 3], [1, 0, 1])
        assert info == {"pose_method": "custom", "custom": True}

        reflection = np.diag([-1., 1., 1., 1.])
        shear = np.eye(4)
        shear[0, 1] = 1
        bad_row = np.eye(4)
        bad_row[3, 0] = 1
        for invalid in (reflection, shear, bad_row, np.full((4, 4), np.nan), np.eye(3)):
            register_pose_method("custom", lambda _: (invalid, {}), overwrite=True)
            with pytest.raises(ValueError, match=r"finite right-handed SE\(3\)"):
                estimate_pose("custom", inp)
    finally:
        unregister_pose_method(" CUSTOM ")
    assert list_pose_methods() == before
    with pytest.raises(ValueError, match=r"Unknown.*custom.*Available methods:.*support_plane_dense"):
        estimate_pose("custom", inp)


def _angle_deg(a, b):
    return np.rad2deg(np.arccos(np.clip(a @ b, -1, 1)))


def test_context_normal_across_steep_camera_pitches():
    world_down = np.array([0., 1., 0.])
    offsets_world = np.array([[-.03, 0, -.02], [-.03, 0, .02], [.03, 0, -.02], [.03, 0, .02]])
    center_cam = np.array([0., 0., .8])
    anchor_cam = center_cam + [.15, 0, 0]
    for theta in (30, 45, 75, 85, 90, 95, 105):
        cam_to_world = Rotation.from_euler("x", -theta, degrees=True).as_matrix()
        inp = PoseEstimationInput(
            center_cam + offsets_world @ cam_to_world, is_anchor=False, anchor_center_cam=anchor_cam,
            support_normal_cam=-world_down @ cam_to_world,
        )
        for method in ("pca1_fixed", "support_plane_dense"):
            pose, _ = estimate_pose(method, inp)
            assert _angle_deg(cam_to_world @ pose[:3, 1], world_down) < 1
            np.testing.assert_allclose(pose[:3, 0], [1, 0, 0], atol=1e-8)
        legacy, _ = estimate_pose("pca1", inp)
        angle = _angle_deg(cam_to_world @ legacy[:3, 1], world_down)
        if theta < 90:
            assert angle < 1
        elif theta > 90:
            assert angle > 179


@pytest.mark.parametrize("normal_axis", ["y", "z"])
def test_context_heading_across_anchor_centerline(normal_axis):
    normal = np.array([0., 0., 1.])
    anchor = np.array([0., 0., .7])
    offsets = np.array([[-.02, -.02, 0], [-.02, .02, 0], [.02, -.02, 0], [.02, .02, 0]])
    previous = None
    for angle in np.linspace(0, np.pi, 13):
        offset = .15 * np.array([np.cos(angle), np.sin(angle), 0.])
        pose, info = estimate_pose("support_plane_dense", PoseEstimationInput(
            anchor + offset + offsets, is_anchor=False, anchor_center_cam=anchor,
            support_normal_cam=-normal, cfg={"context_normal_axis": normal_axis},
        ))
        rotation = pose[:3, :3]
        assert info["normal_axis"] == normal_axis
        np.testing.assert_allclose(rotation[:, "xyz".index(normal_axis)], normal)
        np.testing.assert_allclose(rotation[:, 0], -offset / .15, atol=1e-12)
        if previous is not None:
            step = Rotation.from_matrix(previous.T @ rotation).magnitude()
            assert np.rad2deg(step) == pytest.approx(15.0)
        previous = rotation


@pytest.mark.parametrize("mode", ["pca", "obb"])
def test_dense_anchor_recovers_tilted_box_heading_and_center(mode):
    rotation = Rotation.from_euler("xyz", [24, -19, 31], degrees=True).as_matrix()
    center = np.array([.04, .01, .65])
    long, wide, normal = rotation.T
    u, v = np.meshgrid(np.linspace(-.12, .12, 51), np.linspace(-.045, .045, 25))
    top = center + u.ravel()[:, None] * long + v.ravel()[:, None] * wide
    side = top[:u.shape[1]] + .025 * normal
    dense = np.vstack((top, side))
    # The sparse tracks cover a narrow strip whose longest dimension is the box's short axis.
    points = center + np.array([[-.01, -.04, 0], [-.01, .04, 0], [.01, -.04, 0], [.01, .04, 0]]) @ rotation.T
    volume = center + .012 * normal
    pose, info = estimate_pose("support_plane_dense", PoseEstimationInput(
        points, dense_points_cam=dense, support_normal_cam=-2 * normal, volumetric_center_cam=volume,
        cfg={"inplane_heading_mode": mode, "use_volumetric_center": True},
    ))
    assert np.linalg.det(pose[:3, :3]) == pytest.approx(1)
    assert _angle_deg(pose[:3, 2], normal) < .5
    assert _angle_deg(pose[:3, 0], long) < 2
    np.testing.assert_allclose(pose[:3, 3], volume)
    np.testing.assert_allclose(info["center_offset_cam_m"], volume - points.mean(axis=0))
    assert info["volumetric_center_applied"] and info["support_normal_applied"]
    assert info["normal_source"] == "support_plane"
    assert info["normal_axis"] == "z"
    assert info["inplane_heading_mode"] == mode
    assert info["inplane_anisotropy"] > .15
    assert info["dense_point_count"] == len(dense)


@pytest.mark.parametrize("dense_kind, source, count", [
    ("absent", "sparse_pca_fallback", 0),
    ("line", "sparse_pca_fallback", 20),
    ("plane", "dense_pca_fallback", 20),
])
def test_dense_pose_normal_fallback(dense_kind, source, count):
    points = np.array([[-.03, -.03, .7], [-.03, .03, .7], [.03, -.03, .7], [.03, .03, .7]])
    dense = None
    expected_normal = [0, 0, 1]
    if dense_kind == "line":
        dense = np.column_stack((np.linspace(-.02, .02, 20), np.zeros(20), np.full(20, .7)))
    elif dense_kind == "plane":
        tilt = Rotation.from_euler("x", 20, degrees=True).as_matrix()
        dense = np.tile((points - points.mean(axis=0)) @ tilt.T + points.mean(axis=0), (5, 1))
        expected_normal = tilt[:, 2]
    if dense is not None:
        dense = np.vstack((dense, [np.nan, 0, 0]))

    pose, info = estimate_pose("support_plane_dense", PoseEstimationInput(points, dense_points_cam=dense))
    assert info["normal_source"] == source
    assert info["dense_point_count"] == count
    assert not info["support_normal_applied"] and not info["volumetric_center_applied"]
    np.testing.assert_allclose(pose[:3, 2], expected_normal, atol=1e-8)
    np.testing.assert_allclose(pose[:3, 3], points.mean(axis=0))


def test_dense_cloud_fuses_window_frames_in_cam0(monkeypatch):
    manager = StereoObjectLifterManager()
    manager.cfg = _config("StereoObjectLifter")
    manager.cfg.update(dense_cloud_frames=3, dense_cloud_max_points=10)
    poses = np.tile(np.eye(4), (7, 1, 1))
    poses[:, :3, :3] = Rotation.from_euler("y", np.arange(7)[:, None] * 8, degrees=True).as_matrix()
    poses[:, 0, 3] = .1 + np.arange(7) * .02
    w2c0 = np.linalg.inv(poses[0])
    samples = np.column_stack((np.linspace(-.025, .025, 8), np.zeros(8), np.full(8, .7)))
    visited = []

    def extract(frame, *_):
        visited.append(frame)
        cam0_points = np.vstack((samples + [0, .001 * frame, 0], [.5, .5, 1.]))
        return transform_points(np.linalg.inv(w2c0 @ poses[frame]), cam0_points)

    monkeypatch.setattr("preprocess_stereo.StereoObjectLifter.read_depth", lambda frame: frame)
    engine = SimpleNamespace(extract_dense_object_cloud=extract)
    cloud = manager._dense_cloud(engine, 1, [np.ones((3, 3))] * 7, range(7), poses, [np.eye(3)] * 7, w2c0)
    assert len(visited) == 3 and 1 in visited and 6 in visited
    expected = np.concatenate([samples + [0, .001 * frame, 0] for frame in visited])
    np.testing.assert_allclose(cloud, expected[np.linspace(0, len(expected) - 1, 10, dtype=int)], atol=1e-12)


def test_filter_mask_to_target_rejects_background_blob():
    from preprocess_stereo.StereoObjectLifter import _filter_mask_to_target

    mask = np.zeros((100, 160), dtype=bool)
    mask[60:80, 30:50] = True     # real object
    mask[10:40, 110:150] = True   # larger background false positive
    uv = np.array([[35.0, 65.0], [45.0, 75.0]])
    filtered = _filter_mask_to_target(mask, uv)
    assert filtered[70, 40]
    assert not filtered[25, 130]
    assert int(filtered.sum()) == 20 * 20


def test_compilation_and_datasetgen_object_schema(tmp_path, monkeypatch):
    from utils.utils_io import load_cfg_dynamic_task
    from preprocess.DatasetGen import DatasetGen
    from preprocess_stereo.SpatialStereoPreprocess import CONFIGS, _apply_depth_snapshot, _load_settings
    from preprocess_stereo._common import write_image

    monkeypatch.chdir(ROOT)
    path = CONFIG_ROOT / "PreprocessStereo.yaml"
    cfg = load_cfg_dynamic_task(str(path), str(tmp_path), "pick_cube")
    assert cfg.AriaHands.hand_selection == "right"
    assert cfg.StereoObjectLifter.pose_method.obj2 == "support_plane_dense"
    assert "obj2" in cfg.DINOSAM.dinosam_prompt
    assert cfg.StereoDepth.backend == "foundation_stereo"
    for name in CONFIGS:
        snapshot = Path(cfg[f"{name}_path"])
        assert snapshot.is_file() and snapshot.parent == tmp_path / "preprocess" / "cfg"
        assert yaml.safe_load(snapshot.read_bytes())
    settings, sgbm = _load_settings(path, "pick_cube", (0., 0., 0.), False, "sgbm")
    foundation, _ = _load_settings(path, "pick_cube", (0., 0., 0.), False, None)
    assert settings["stereo_backend"] == sgbm["backend"] == "sgbm"
    assert settings["settings_sha256"] != foundation["settings_sha256"]
    _apply_depth_snapshot(cfg, settings)
    assert cfg.StereoDepth.backend == "sgbm"
    compiled_depth = yaml.safe_load(Path(cfg.StereoDepth_path).read_bytes())
    compiled_master = yaml.safe_load((Path(cfg.StereoDepth_path).parent / "Preprocess.yaml").read_bytes())
    assert compiled_depth == compiled_master["StereoDepth"] == sgbm

    K, mask, depth, uv = _object_scene()
    volumes = []
    prep = tmp_path / "preprocess"
    for i in range(4):
        folder = prep / "all_data" / f"{i:05d}"
        folder.mkdir(parents=True)
        path = folder / "rgb.png"
        write_image(path, np.zeros((*mask.shape, 3), np.uint8))
        write_image(folder / "depth_stereo.png", encode_depth_mm(depth, depth > 0))
        write_image(folder / "mask_obj1.png", 255 * mask.astype(np.uint8))
        write_json(folder / "aria_cam_rgb.json", {"idx": i, "k": K.tolist(), "c2w": np.eye(4).tolist()})
        volumes.append(str(path))
    write_json(prep / "cotracker_results.json",
               {"obj1": {"tracks": [uv.tolist()] * 4, "visibility": [[True] * len(uv)] * 4}})
    manager = StereoObjectLifterManager()
    manager.process(volumes[-1], cfg.StereoObjectLifter_path, len(volumes) - 1, volumes, tmp_path)
    pose_info = manager.result["objects"]["obj1"]["info"]
    assert pose_info["pose_method"] == "support_plane_dense"
    assert pose_info["normal_source"] == "support_plane"
    assert pose_info["dense_point_count"] == cfg.StereoObjectLifter.dense_cloud_max_points
    assert (prep / "camtriangulator_vis.ply").stat().st_size > 0
    assert (prep / "camtriangulator_vis.png").stat().st_size > 0
    dataset = DatasetGen(str(tmp_path), cfg.DatasetGen_path)
    assert dataset.anchor_key == "obj1"
    obj = dataset.objs_meta["obj1"]
    np.testing.assert_allclose(obj["pts_w"], unproject(uv, 0.70, K), atol=0.001)
    np.testing.assert_allclose(obj["pts_ok"].mean(axis=0), np.zeros(3), atol=1e-7)


def test_qa_grasp_onset_and_head_offset_residual(tmp_path):
    from preprocess_stereo._common import frame_dir, read_json

    offset = np.array([0.035, 0.018, 0.014])
    rotations = Rotation.from_euler("xyz", [[0, 0, 0], [2, 4, 1], [15, 3, 0],
                                          [4, 21, -3], [23, 14, -9]], degrees=True).as_matrix()
    frame_centers = []
    for i, rotation in enumerate(rotations):
        d2w = np.eye(4)
        d2w[:3, :3] = rotation
        center = np.array([0.4, 0.1, 0.8]) + rotation @ offset
        frame_centers.append({"idx": i, "center_world": center.tolist()})
        write_json(frame_dir(tmp_path, i) / "aria_cam_rgb.json", {"d2w": d2w.tolist()})
        hand = np.eye(4)
        hand[0, 3] = 0.06
        write_json(frame_dir(tmp_path, i) / "training_data.json", {"entities": {
            "hands": {"right": {"grasp": float(i >= 2), "T_hand_to_world": hand.tolist()}},
            "objects": {"obj1": {"T_obj_to_world": hand.tolist()},
                        "obj2": {"T_obj_to_world": np.eye(4).tolist()}},
        }})
    objects = {"anchor_key": "obj1", "objects": {
        "obj1": {"frame_centers": frame_centers, "points": [], "lifted_point_count": 0,
                 "pose_method": "pca1", "mask_valid_depth_ratio": 0.9},
    }}
    report = generate_stereo_qa_report(tmp_path, {"baseline_m": 0.065}, {}, {}, objects, _config("StereoQA"))
    [onset] = report["grasp_contact"]["onsets"]
    assert onset["idx"] == 2 and onset["object"] == "obj2"
    assert onset["distance_m"] == pytest.approx(0.06)
    drift = report["head_offset_rotation_drift"]
    np.testing.assert_allclose(drift["fitted_device_offset_m"], offset, atol=1e-8)
    assert drift["high_rotation_median_residual_m"] < 1e-8
    assert read_json(tmp_path / "preprocess" / "stereo_qa_report.json") == report
