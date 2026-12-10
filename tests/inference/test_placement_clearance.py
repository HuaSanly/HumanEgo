"""Configuration and CPU coverage for placement clearance post-processing."""

from dataclasses import replace
import json

import numpy as np
import pytest
import torch
import yaml
from scipy.spatial.transform import Rotation

from lerobot_policy_humanego import modeling_humanego
from lerobot_policy_humanego.config import load_config, placement_clearance_for_side
from lerobot_policy_humanego.data_types import ObjectState, SceneState
from lerobot_policy_humanego.diagnostics import RequestTrace
from lerobot_policy_humanego.modeling_humanego import _guard_placement_clearance
from lerobot_policy_humanego.perception import mirror_pose
from lerobot_policy_humanego.server import _artifact_identity, server_config

from test_adapter_boundaries import PARAMS, adapter_input


DEFAULTS = {
    "enabled": False,
    "target_object_key": None,
    "clearance_above_top_m": 0.04,
    "min_height_m": 0.0,
    "horizontal_margin_m": 0.06,
    "horizontal_blend_m": 0.05,
    "max_lift_m": 0.12,
    "require_closed_gripper": True,
}
ENABLED = DEFAULTS | {"enabled": True}


@pytest.fixture
def config_files(tmp_path):
    params = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))
    for name in ("intrinsics_path", "extrinsics_path"):
        params["camera"][name] = str(PARAMS.parent / params["camera"][name])
    task = yaml.safe_load((PARAMS.parent / "tasks/pick_cube.yaml").read_text(encoding="utf-8"))
    (tmp_path / "tasks").mkdir()
    task_path = tmp_path / "tasks/pick_cube.yaml"
    task_path.write_text(yaml.safe_dump(task), encoding="utf-8")
    return tmp_path / "params.yaml", params, task_path, task


def test_config_defaults_normalization_and_task_merge(config_files):
    path, params, task_path, task = config_files
    expected = DEFAULTS | {"arms": {"right": {}, "left": {}}}
    assert load_config(PARAMS).deployment["placement_clearance"] == expected
    del params["deployment"]["placement_clearance"]
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    assert load_config(path).deployment["placement_clearance"] == expected

    params["deployment"]["placement_clearance"] = {
        "target_object_key": "obj2",
        "clearance_above_top_m": 0,
        "min_height_m": 1,
        "horizontal_margin_m": 0,
        "horizontal_blend_m": 1,
        "max_lift_m": 1,
        "arms": {"right": {"min_height_m": 2, "enabled": False}},
    }
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    task["placement_clearance"] = {
        "enabled": True,
        "target_object_key": None,
        "arms": {
            "right": {"enabled": True, "horizontal_blend_m": 0},
            "left": {"enabled": False, "target_object_key": "obj1", "require_closed_gripper": False},
        },
    }
    task_path.write_text(yaml.safe_dump(task), encoding="utf-8")

    settings = load_config(path, arm_mode="bimanual").deployment["placement_clearance"]
    right = placement_clearance_for_side(settings, "right")
    left = placement_clearance_for_side(settings, "left")
    assert right == ENABLED | {
        "min_height_m": 2.0, "clearance_above_top_m": 0.0, "horizontal_margin_m": 0.0,
        "horizontal_blend_m": 0.0, "max_lift_m": 1.0,
    }
    assert left == right | {
        "enabled": False, "target_object_key": "obj1", "require_closed_gripper": False,
        "min_height_m": 1.0, "horizontal_blend_m": 1.0,
    }
    for resolved in (right, left):
        assert all(type(value) is float for key, value in resolved.items() if key.endswith("_m"))


@pytest.mark.parametrize(
    "settings, message",
    [
        ([], "must be a mapping"),
        ({"typo": True}, "has unknown settings"),
        ({"arms": []}, r"\.arms must be a mapping"),
        ({"arms": {"third": {}}}, r"\.arms must be a mapping"),
        ({"arms": {"right": None}}, r"\.arms\.right must be a mapping"),
        ({"arms": {"left": {"typo": 0}}}, r"\.arms\.left has unknown settings"),
        ({"arms": {"left": {"enabled": 1}}}, r"\.arms\.left\.enabled must be a boolean"),
        ({"enabled": "true"}, r"\.enabled must be a boolean"),
        ({"require_closed_gripper": 0}, r"\.require_closed_gripper must be a boolean"),
        ({"target_object_key": "missing"}, r"\.target_object_key must be null or name"),
        ({"target_object_key": 1}, r"\.target_object_key must be null or name"),
        ({"clearance_above_top_m": -0.02}, r"\.clearance_above_top_m must be a finite"),
        ({"min_height_m": float("nan")}, r"\.min_height_m must be a finite"),
        ({"horizontal_margin_m": float("inf")}, r"\.horizontal_margin_m must be a finite"),
        ({"horizontal_blend_m": True}, r"\.horizontal_blend_m must be a finite"),
        ({"arms": {"right": {"max_lift_m": "0.12"}}}, r"\.arms\.right\.max_lift_m must be a finite"),
    ],
)
@pytest.mark.parametrize("source", ["deployment", "task"])
def test_invalid_config(config_files, settings, message, source):
    path, params, task_path, task = config_files
    if source == "deployment":
        params["deployment"]["placement_clearance"] = settings
    else:
        task["placement_clearance"] = settings
        task_path.write_text(yaml.safe_dump(task), encoding="utf-8")
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"placement_clearance.*{message}"):
        load_config(path)


@pytest.fixture
def scene():
    normal = np.array([0.6, 0.0, -0.8])
    target = ObjectState(np.eye(4))
    target.T_in_cam[:3, 3] = [0.2, 0.0, 0.8]
    target.grasp_center_info = {
        "support_normal_cam": normal.tolist(),
        "support_intercept_m": 0.0795 - float(target.T_in_cam[:3, 3] @ normal),
        "h_top_m": 0.0795,
        "horiz_radius_m": 0.04,
        "w_min_m": 0.125,
    }
    return SceneState(
        {"obj1": target, "obj2": ObjectState(np.eye(4))}, target, np.eye(4), 1.0,
        latched_object="obj2",
    )


def poses_at_height(scene, height, distances):
    target = scene.objects["obj1"]
    info = target.grasp_center_info
    normal = np.asarray(info["support_normal_cam"])
    poses = np.repeat(np.eye(4)[None], len(distances), axis=0)
    poses[:, :3, 3] = target.T_in_cam[:3, 3] + (height - info["h_top_m"]) * normal
    poses[:, 1, 3] += distances
    return poses


@pytest.mark.parametrize(
    "scene_changes, settings_changes, distance, height",
    [
        ({}, {"enabled": False}, 0.0, 0.04),
        ({"latched_object": None}, {}, 0.0, 0.04),
        ({"gripper": 0.5}, {}, 0.0, 0.04),
        ({"gripper": 0.0}, {}, 0.0, 0.04),
        ({"objects": {}}, {}, 0.0, 0.04),
        ({"model_anchor_key": "missing"}, {}, 0.0, 0.04),
        ({}, {"target_object_key": "obj2"}, 0.0, 0.04),
        ({}, {"max_lift_m": 0.0}, 0.0, 0.04),
        ({}, {}, 0.20, 0.04),
        ({}, {}, 0.0, 0.13),
    ],
)
def test_skips_preserve_pose_identity(scene, scene_changes, settings_changes, distance, height):
    poses = poses_at_height(scene, height, [distance])
    guarded, meta = _guard_placement_clearance(
        poses, replace(scene, **scene_changes), np.eye(4), ENABLED | settings_changes
    )
    assert guarded is poses
    assert meta is None
    np.testing.assert_array_equal(poses, poses_at_height(scene, height, [distance]))


@pytest.mark.parametrize(
    "changes",
    [
        None,
        {},
        {"support_normal_cam": None},
        {"support_normal_cam": [0, 1]},
        {"support_normal_cam": [0, 0, 0.98]},
        {"support_normal_cam": [0, float("nan"), 1]},
        {"support_normal_cam": [0, "invalid", 1]},
        {"support_intercept_m": None},
        {"support_intercept_m": float("inf")},
        {"h_top_m": 0.0},
    ],
)
def test_skips_unreliable_support_plane(scene, changes):
    poses = poses_at_height(scene, 0.04, [0.0])
    original = poses.copy()
    target = scene.objects["obj1"]
    target.grasp_center_info = target.grasp_center_info | changes if changes else changes
    guarded, meta = _guard_placement_clearance(poses, scene, np.eye(4), ENABLED)
    assert guarded is poses
    assert meta is None
    np.testing.assert_array_equal(poses, original)


@pytest.mark.parametrize("invalid", ["target", "alignment", "poses"])
def test_skips_nonfinite_geometry(scene, invalid):
    poses = poses_at_height(scene, 0.04, [0.0])
    alignment = np.eye(4)
    if invalid == "target":
        scene.objects["obj1"].T_in_cam[0, 3] = np.nan
    elif invalid == "alignment":
        alignment[0, 3] = np.inf
    else:
        poses[0, 0, 3] = np.nan
    original = poses.copy()
    guarded, meta = _guard_placement_clearance(poses, scene, alignment, ENABLED)
    assert guarded is poses and meta is None
    np.testing.assert_array_equal(poses, original)


def test_lift_direction_smooth_blend_and_cap(scene):
    poses = poses_at_height(scene, 0.04, [0, 0.10, 0.1125, 0.125, 0.1375, 0.15, 0.19])
    poses[:, :3, :3] = Rotation.from_euler("x", 25, degrees=True).as_matrix()
    original = poses.copy()
    guarded, meta = _guard_placement_clearance(poses, scene, np.eye(4), ENABLED)
    normal = np.asarray(scene.objects["obj1"].grasp_center_info["support_normal_cam"])
    expected_lifts = 0.0795 * np.array([1, 1, 0.84375, 0.5, 0.15625, 0, 0])
    np.testing.assert_allclose(
        guarded[:, :3, 3] - poses[:, :3, 3], expected_lifts[:, None] * normal, atol=1e-12
    )
    np.testing.assert_array_equal(guarded[-1], poses[-1])
    np.testing.assert_array_equal(guarded[:, :3, :3], poses[:, :3, :3])
    np.testing.assert_array_equal(guarded[:, 3], poses[:, 3])
    np.testing.assert_array_equal(poses, original)
    assert meta["target_object_key"] == "obj1" and meta["affected_steps"] == 5
    expected_geometry = {
        "h_top_m": 0.0795, "min_surface_height_m": 0.1195, "obj_horiz_radius_m": 0.04,
        "inner_radius_m": 0.10, "max_lift_m": 0.0795, "min_input_height_m": 0.04,
        "min_guarded_height_m": 0.04 + expected_lifts[4],
    }
    assert {key: meta[key] for key in expected_geometry} == pytest.approx(expected_geometry)

    capped, meta = _guard_placement_clearance(poses, scene, np.eye(4), ENABLED | {"max_lift_m": 0.02})
    np.testing.assert_allclose(
        (capped[:, :3, 3] - poses[:, :3, 3]) @ normal,
        np.minimum(expected_lifts, 0.02),
        atol=1e-12,
    )
    assert meta["max_lift_m"] == pytest.approx(0.02)


@pytest.mark.parametrize("width, radius", [(0.125, 0.0625), (float("nan"), 0.0)])
def test_hard_edge_width_fallback_and_absolute_height(scene, width, radius):
    poses = poses_at_height(scene, 0.04, [0.015625, 0.125])
    scene.gripper = 0.1
    info = scene.objects["obj1"].grasp_center_info
    info.update(horiz_radius_m=-1.0, w_min_m=width)
    settings = ENABLED | {
        "target_object_key": "obj1", "require_closed_gripper": False,
        "min_height_m": 0.14, "horizontal_blend_m": 0.0, "horizontal_margin_m": 0.03125,
    }
    guarded, meta = _guard_placement_clearance(poses, scene, np.eye(4), settings)
    assert meta["obj_horiz_radius_m"] == pytest.approx(radius)
    assert meta["affected_steps"] == 1
    assert meta["min_guarded_height_m"] == pytest.approx(0.14)
    np.testing.assert_array_equal(guarded[1], poses[1])


def test_guard_uses_aligned_hand_and_is_mirror_equivariant(scene):
    poses = poses_at_height(scene, 0.14, [0.0])
    normal = np.asarray(scene.objects["obj1"].grasp_center_info["support_normal_cam"])
    rotation = Rotation.from_euler("y", 65, degrees=True).as_matrix()
    poses[:, :3, :3] = rotation
    alignment = np.eye(4)
    alignment[:3, :3] = Rotation.from_euler("x", 25, degrees=True).as_matrix()
    alignment[:3, 3] = rotation.T @ (-0.10 * normal)
    unchanged, meta = _guard_placement_clearance(poses, scene, np.eye(4), ENABLED)
    assert unchanged is poses and meta is None
    right, right_meta = _guard_placement_clearance(poses, scene, alignment, ENABLED)
    assert right_meta["min_input_height_m"] == pytest.approx(0.04)
    assert right_meta["min_guarded_height_m"] == pytest.approx(0.1195)

    target = scene.objects["obj1"]
    mirrored = ObjectState(
        mirror_pose(target.T_in_cam),
        grasp_center_info=target.grasp_center_info | {"support_normal_cam": [-0.6, 0.0, -0.8]},
    )
    left_scene = replace(scene, objects=scene.objects | {"obj1": mirrored})
    left, left_meta = _guard_placement_clearance(
        mirror_pose(poses), left_scene, mirror_pose(alignment), ENABLED
    )
    assert left_meta == right_meta
    np.testing.assert_allclose(left, mirror_pose(right))


@pytest.mark.parametrize("enabled", [False, True])
def test_predict_side_logs_and_writes_guarded_actions(scene, tmp_path, monkeypatch, caplog, enabled):
    adapter, prepared, grasp = adapter_input()
    prepared = replace(prepared, scene=scene, scenes={})
    adapter.placement_clearance = DEFAULTS | {"enabled": enabled}
    adapter.policy.decode_ee_in_cam.return_value = poses_at_height(scene, 0.04, [0.0])[0].astype(np.float32)
    adapter.policy.prepare_image.return_value = torch.zeros((1, 3, 2, 2))
    adapter.policy.build_ict.return_value = np.zeros((1, 1)), np.ones((1, 1), dtype=bool)
    adapter.policy.compute_anchor_uv.return_value = None
    adapter.policy.noise = torch.zeros(1)
    trace = RequestTrace(tmp_path)
    monkeypatch.setattr(modeling_humanego, "current_trace", lambda: trace)
    caplog.set_level("INFO", logger=modeling_humanego.logger.name)

    actions, done = adapter._predict_side(prepared, "right")
    output = tmp_path / "output"
    raw = np.load(output / "predicted_ee_actions.npy")
    guarded = output / "clearance_guarded_ee_actions.npy"
    metadata = output / "placement_clearance.json"
    np.testing.assert_array_equal(actions[:, -1], grasp[:, 0])
    assert done == 0.2 and not trace.write_errors
    if enabled:
        np.testing.assert_array_equal(actions, np.load(guarded))
        np.testing.assert_array_equal(actions[:, 3:], raw[:, 3:])
        info = scene.objects["obj1"].grasp_center_info
        heights = actions[:, :3] @ info["support_normal_cam"] + info["support_intercept_m"]
        np.testing.assert_allclose(heights, 0.1195, atol=1e-7)
        meta = json.loads(metadata.read_text(encoding="utf-8"))
        assert meta["target_object_key"] == "obj1" and meta["affected_steps"] == 50
        assert "placement_clearance_applied" in caplog.text
        assert "side=right target=obj1 h_top_m=0.0795 min_height_m=0.1195 affected_steps=50" in caplog.text
    else:
        np.testing.assert_array_equal(actions, raw)
        assert not guarded.exists() and not metadata.exists()
        assert "placement_clearance_applied" not in caplog.text


@pytest.mark.parametrize("mode", ["single_right", "single_left", "bimanual"])
def test_artifact_identity_uses_only_enabled_serving_arms(mode):
    config = load_config(PARAMS, arm_mode=mode)
    cfg = server_config(config)
    deployment = {key: value for key, value in config.deployment.items() if key != "placement_clearance"}
    legacy = _artifact_identity(replace(config, deployment=deployment), cfg, {}, "noise", {})
    assert _artifact_identity(config, cfg, {}, "noise", {}) == legacy
    for settings, changes in (
        (DEFAULTS | {"max_lift_m": 0.04}, False),
        (ENABLED, True),
        (DEFAULTS | {"arms": {"left": {"enabled": True}}}, mode != "single_right"),
        (ENABLED | {"arms": {"left": {"enabled": False}}}, mode != "single_left"),
    ):
        updated = replace(config, deployment=deployment | {"placement_clearance": settings})
        identity = _artifact_identity(updated, cfg, {}, "noise", {})
        assert (identity != legacy) is changes
