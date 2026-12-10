"""Adapter boundaries and CPU regression checks for the cached ODE."""

from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import yaml
from scipy.spatial.transform import Rotation

from lerobot_policy_humanego.data_types import (
    ObjectState,
    PreparedObservation,
    SceneState,
    StereoFrame,
)
from lerobot_policy_humanego import modeling_humanego
from lerobot_policy_humanego.config import grasp_assist_for_side, load_config
from lerobot_policy_humanego.configuration_humanego import HumanEgoConfig
from lerobot_policy_humanego.modeling_humanego import HumanEgoPolicy, _assist_grasp_poses
from lerobot_policy_humanego.policy import ICTPolicy
from training.FlowMatchingModel import FlowMatchingModel


PARAMS = Path(__file__).resolve().parents[2] / "cfg/inference/params.yaml"


def adapter_input(frame_mode="anchor_frame"):
    adapter = HumanEgoPolicy.__new__(HumanEgoPolicy)
    torch.nn.Module.__init__(adapter)
    original = Mock()
    original.device = "cpu"
    original.frame_mode = frame_mode
    original.build_ict.return_value = (None, None)
    original.decode_ee_in_cam.return_value = np.eye(4, dtype=np.float32)
    pos = np.zeros((50, 3), np.float32)
    rot = np.tile([1, 0, 0, 1, 0, 0], (50, 1)).astype(np.float32)
    grasp = np.full((50, 1), 0.64321, np.float32)
    original.infer.return_value = ({"right": (pos, rot, grasp)}, 0.2)
    adapter.policy = original
    adapter.arm_mode = "single_right"
    adapter.T_align = np.eye(4)
    adapter.grasp_assist = {}
    adapter.placement_clearance = {}
    adapter.trajectory_smoothing = {}
    image = np.zeros((480, 640, 3), np.uint8)
    obj = ObjectState(np.eye(4))
    scene = SceneState(
        {"bread": obj, "plate": ObjectState(np.eye(4))},
        obj,
        np.eye(4),
        0.0,
        model_anchor_key="bread",
    )
    prepared = PreparedObservation(StereoFrame(image, image), scene, image, np.eye(3))
    return adapter, prepared, grasp


@pytest.mark.parametrize("kind", ["grasp", "done"])
def test_nonfinite_predictions_fail(kind):
    adapter, prepared, grasp = adapter_input()
    if kind == "grasp":
        grasp[0] = np.nan
    else:
        prediction, _ = adapter.policy.infer.return_value
        adapter.policy.infer.return_value = (prediction, np.nan)
    with pytest.raises(ValueError, match="non-finite"):
        adapter.predict_action_chunk(prepared)


@pytest.mark.parametrize("frame_mode", ["anchor_frame", "camera_frame"])
def test_reference_frame_and_continuous_grasp(frame_mode):
    adapter, prepared, grasp = adapter_input(frame_mode)
    action = adapter.predict_action_chunk(prepared)
    np.testing.assert_array_equal(action[0, :, -1].numpy(), grasp[:, 0])
    assert action.shape == (1, 50, 10)
    expected_reference = (
        prepared.scene.reference_anchor if frame_mode == "anchor_frame" else None
    )
    assert adapter.policy.build_ict.call_args.kwargs["anchor_key"] == "bread"
    assert (
        adapter.policy.build_ict.call_args.kwargs["reference_anchor"] is expected_reference
    )
    assert (
        adapter.policy.compute_anchor_uv.call_args.args[0]
        is prepared.scene.objects["bread"]
    )
    assert adapter.policy.decode_ee_in_cam.call_count == 50
    assert all(
        call.args[2] is expected_reference
        for call in adapter.policy.decode_ee_in_cam.call_args_list
    )


def test_camera_frame_checkpoint_can_be_loaded(monkeypatch):
    original = Mock(
        single_hand=True,
        single_hand_side="right",
        action_mode="absolute",
        frame_mode="camera_frame",
        pred_horizon=50,
        use_pcd_features=False,
        num_inference_steps=20,
        noise=torch.zeros((1, 50, 10)),
        model=torch.nn.Identity(),
    )
    monkeypatch.setattr(modeling_humanego, "ICTPolicy", Mock(return_value=original))
    serving = Mock(
        policy={"noise_seed": 0}, extrinsics={"T_EE_from_hand": np.eye(4)}, deployment={}
    )
    adapter = HumanEgoPolicy(HumanEgoConfig(device="cpu", push_to_hub=False), serving)
    assert adapter.policy is original
    assert adapter.chunk_inference_spec().execution_steps == 50


@pytest.mark.parametrize("pre_norm", [True, False])
@pytest.mark.parametrize("region_attn", [True, False])
@pytest.mark.parametrize("done_in_flow", [True, False])
@torch.no_grad()
def test_cached_ode_matches_forward_loop(pre_norm, region_attn, done_in_flow):
    generator = torch.Generator().manual_seed(42)
    model = FlowMatchingModel(
        pred_horizon=5, max_ict=3, img_size=(8, 12), patch_size=4,
        vision_embed_dim=16, num_decoder_layers=2, num_heads=4,
        use_pre_norm=pre_norm, use_region_attn=region_attn, use_done_in_flow=done_in_flow,
    ).eval()
    inputs = dict(
        x_rgb=torch.rand(2, 3, 8, 12, generator=generator),
        x_ict=torch.randn(2, 3, model.ict_dim, generator=generator),
        ict_mask=torch.tensor([[True, False, False], [True, True, False]]),
        x_pcd=torch.randn(2, 3, 64, 3, generator=generator),
        anchor_uv=torch.rand(2, 2, generator=generator) if region_attn else None,
    )
    noise = torch.randn(2, 5, model.action_dim, generator=generator)
    original = noise.clone()
    steps = 20
    for step in range(steps):
        out = model(**inputs, x_t=original, t=torch.full((2, 1), step * (1 / steps)))
        original = original + out["v_pred"] * (1 / steps)

    with (
        patch.object(model.head_2d_trace, "forward", side_effect=AssertionError),
        patch.object(model.head_future_state, "forward", side_effect=AssertionError),
    ):
        cached, done = model.solve_ode_cached(
            **inputs, noise=noise, num_inference_steps=steps,
        )
    assert torch.allclose(cached, original, atol=1e-5, rtol=1e-5)
    if done_in_flow:
        assert done is None and "done_logit" not in out
    else:
        assert torch.allclose(done, out["done_logit"], atol=1e-5, rtol=1e-5)
    assert {"grid_x", "grid_y"}.isdisjoint(model.state_dict())


@pytest.mark.parametrize("done_in_flow", [True, False])
def test_ict_policy_cached_ode_and_graph_cpu_fallback(tmp_path, done_in_flow):
    architecture = {
        "single_hand": True, "pred_horizon": 5, "max_ict": 3,
        "patch_size": 4, "vision_embed_dim": 16, "num_decoder_layers": 2, "num_heads": 4,
        "use_pcd_features": False, "use_aux_obj_dynamics": False,
        "use_aux_visual_foresight": True, "use_aux_temporal_contrastive": True,
        "use_region_attn": True, "use_done_in_flow": done_in_flow,
    }
    model = FlowMatchingModel(**architecture, img_size=(8, 12))
    checkpoint = tmp_path / "latest.pt"
    torch.save({"model": model.state_dict()}, checkpoint)
    (tmp_path / "config.json").write_text(json.dumps(architecture | {"image_size": [8, 12]}))
    (tmp_path / "dataset_stats.json").write_text(
        json.dumps({"pos": {"mean": [0, 0, 0], "std": [1, 1, 1]}})
    )
    policy = ICTPolicy({"ckpt": str(checkpoint), "num_inference_steps": 20}, device="cpu")
    assert policy.ode_cache is True
    assert policy.cuda_graph is False
    generator = torch.Generator().manual_seed(43)
    policy.noise = torch.randn(1, 5, policy.action_dim, generator=generator)
    inputs = (
        torch.rand(1, 3, 8, 12, generator=generator),
        torch.randn(1, 3, policy.ict_dim, generator=generator),
        torch.tensor([[True, True, False]]),
        torch.tensor([[0.4, 0.7]]),
    )
    policy.ode_cache = False
    expected, expected_done = policy.infer(*inputs)
    policy.ode_cache = True
    for graph in (False, True):
        policy.cuda_graph = graph
        with torch.inference_mode():
            actual, actual_done = policy.infer(*inputs)
        assert policy._ode_graph_state is None
        for a, b in zip(actual["right"], expected["right"], strict=True):
            np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
        assert actual_done == pytest.approx(expected_done, abs=1e-5, rel=1e-5)


def test_smoothing_starts_from_each_measured_ee_pose(monkeypatch):
    adapter, prepared, grasp = adapter_input()
    adapter.trajectory_smoothing = {"enabled": True, "alpha_pos": 0.5, "alpha_rot": 0.5}
    adapter.T_align[0, 3] = 0.1
    prepared.scene.hand_in_cam[0, 3] = 0.1
    target = np.eye(4)
    target[:2, :2] = [[0, -1], [1, 0]]
    target[0, 3] = 0.4
    adapter.policy.decode_ee_in_cam.return_value = target
    record_done = Mock()
    monkeypatch.setattr(modeling_humanego, "record_done_probability", record_done)

    actions = adapter.predict_action_chunk(prepared).numpy()[0]
    np.testing.assert_allclose(actions[:2, 0], [0.2, 0.3])
    cos, sin = np.cos(np.pi / 4), np.sin(np.pi / 4)
    np.testing.assert_allclose(actions[0, 3:9], [cos, -sin, sin, cos, 0, 0])
    np.testing.assert_array_equal(actions[:, -1], grasp[:, 0])
    record_done.assert_called_once_with(0.2, None)

    prepared.scene.hand_in_cam[0, 3] = 0.3
    actions = adapter.predict_action_chunk(prepared).numpy()[0]
    np.testing.assert_allclose(actions[:2, 0], [0.3, 0.35])


@pytest.fixture
def grasp_assist_settings():
    return load_config(PARAMS).deployment["grasp_assist"] | {"enabled": True}


@pytest.fixture
def grasp_assist_params(tmp_path):
    params = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))
    params["tasks_dir"] = str((PARAMS.parent / "tasks").resolve())
    for name in ("intrinsics_path", "extrinsics_path"):
        params["camera"][name] = str(PARAMS.parent / params["camera"][name])
    return tmp_path / "params.yaml", params


def test_grasp_assist_config_defaults_and_normalization(grasp_assist_params):
    path, params = grasp_assist_params
    expected_defaults = params["deployment"].pop("grasp_assist")
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    assert load_config(path).deployment["grasp_assist"] == expected_defaults
    assert expected_defaults["enabled"] is False
    assert expected_defaults["estimate_volume_center"] is True
    assert expected_defaults["max_approach_step_m"] == 0.003
    assert expected_defaults["ramp_from_chunk_start"] is True
    assert expected_defaults["delay_close_for_ramp"] is True

    configured = {
        "enabled": True,
        "estimate_volume_center": False,
        "target_object_key": "obj2",
        "trigger_distance_m": 1,
        "position_gain": 1,
        "max_correction_m": 0,
        "target_offset_cam_m": [1, 0, -0.25],
        "approach_ramp_steps": 0,
        "max_approach_step_m": 0,
        "ramp_from_chunk_start": False,
        "delay_close_for_ramp": False,
        "hold_steps": 0,
        "release_ramp_steps": 0,
    }
    params["deployment"]["grasp_assist"] = configured
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    settings = load_config(path).deployment["grasp_assist"]
    assert settings == (expected_defaults | configured)
    assert settings["estimate_volume_center"] is False
    for key in (
        "trigger_distance_m", "position_gain", "max_correction_m", "max_approach_step_m"
    ):
        assert type(settings[key]) is float
    assert all(type(value) is float for value in settings["target_offset_cam_m"])


def test_grasp_assist_arm_overrides_are_validated_and_resolved(grasp_assist_params):
    path, params = grasp_assist_params
    settings = params["deployment"]["grasp_assist"]
    settings["target_offset_cam_m"] = [0.02, 0, 0]
    settings["arms"] = {
        "right": {
            "enabled": True,
            "max_approach_step_m": 0,
            "ramp_from_chunk_start": False,
            "delay_close_for_ramp": True,
        },
        "left": {
            "target_offset_cam_m": [0.04, 0.01, 0],
            "position_gain": 1,
            "max_approach_step_m": None,
            "ramp_from_chunk_start": True,
            "delay_close_for_ramp": False,
        },
    }
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    configured = load_config(path, arm_mode="bimanual").deployment["grasp_assist"]
    right = grasp_assist_for_side(configured, "right")
    left = grasp_assist_for_side(configured, "left")
    assert right["enabled"] is True and left["enabled"] is False
    assert right["target_offset_cam_m"] == [0.02, 0.0, 0.0]
    assert left["target_offset_cam_m"] == [-0.04, 0.01, 0.0]
    assert left["position_gain"] == 1.0
    assert right["max_approach_step_m"] == 0.0
    assert type(right["max_approach_step_m"]) is float
    assert left["max_approach_step_m"] is None
    assert right["ramp_from_chunk_start"] is False and left["ramp_from_chunk_start"] is True
    assert right["delay_close_for_ramp"] is True and left["delay_close_for_ramp"] is False
    assert configured["arms"]["left"]["target_offset_cam_m"] == [0.04, 0.01, 0.0]

    settings["arms"]["left"]["position_gain"] = 2
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    with pytest.raises(ValueError, match=r"grasp_assist\.arms\.left\.position_gain"):
        load_config(path, arm_mode="bimanual")


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (None, "must be a mapping"),
        ({"unexpected": 1}, "unknown settings"),
        ({"enabled": 1}, "enabled"),
        ({"estimate_volume_center": 1}, "estimate_volume_center must be a boolean"),
        ({"estimate_volume_center": "true"}, "estimate_volume_center must be a boolean"),
        ({"target_object_key": "missing"}, "target_object_key"),
        ({"target_object_key": ["obj2"]}, "target_object_key"),
        ({"grasp_threshold": 0.0}, "grasp_threshold"),
        ({"grasp_threshold": 1.0}, "grasp_threshold"),
        ({"grasp_threshold": "0.65"}, "grasp_threshold"),
        ({"trigger_distance_m": 0}, "trigger_distance_m"),
        ({"trigger_distance_m": float("inf")}, "trigger_distance_m"),
        ({"position_gain": 1.01}, "position_gain"),
        ({"position_gain": False}, "position_gain"),
        ({"max_correction_m": -0.01}, "max_correction_m"),
        ({"max_correction_m": float("nan")}, "max_correction_m"),
        ({"target_offset_cam_m": [0, 0]}, "target_offset_cam_m"),
        ({"target_offset_cam_m": [0, 0, float("nan")]}, "target_offset_cam_m"),
        ({"target_offset_cam_m": [0, 0, "0"]}, "target_offset_cam_m"),
        ({"approach_ramp_steps": -1}, "approach_ramp_steps"),
        ({"hold_steps": True}, "hold_steps"),
        ({"release_ramp_steps": 2.0}, "release_ramp_steps"),
    ],
)
def test_invalid_grasp_assist_config(grasp_assist_params, settings, message):
    path, params = grasp_assist_params
    params["deployment"]["grasp_assist"] = settings
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"deployment\.grasp_assist.*{message}"):
        load_config(path)


@pytest.mark.parametrize("side", [None, "right", "left"])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_approach_step_m", False),
        ("max_approach_step_m", -0.001),
        ("max_approach_step_m", float("nan")),
        ("max_approach_step_m", float("inf")),
        ("max_approach_step_m", float("-inf")),
        ("max_approach_step_m", "0.003"),
        ("ramp_from_chunk_start", 1),
        ("ramp_from_chunk_start", "true"),
        ("delay_close_for_ramp", 0),
        ("delay_close_for_ramp", None),
    ],
)
def test_invalid_grasp_assist_ramp_setting(grasp_assist_params, side, key, value):
    path, params = grasp_assist_params
    settings = params["deployment"]["grasp_assist"]
    section = r"deployment\.grasp_assist"
    if side is not None:
        settings = settings["arms"][side]
        section += rf"\.arms\.{side}"
    settings[key] = value
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{section}\.{key} must be"):
        load_config(path, arm_mode="bimanual")


def test_grasp_assist_ramps_and_holds_with_bounded_correction(grasp_assist_settings):
    _, prepared, _ = adapter_input()
    prepared.scene.objects["bread"].T_in_cam[:3, 3] = [0.10, 0.08, 0]
    settings = grasp_assist_settings | {
        "target_object_key": "bread",
        "approach_ramp_steps": 3,
        "max_approach_step_m": None,
        "ramp_from_chunk_start": False,
        "delay_close_for_ramp": False,
        "hold_steps": 2,
        "release_ramp_steps": 2,
        "max_correction_m": 0.05,
    }
    poses = np.tile(np.eye(4), (10, 1, 1))
    poses[:, 0, 3] = np.arange(10) * 0.01
    angles = np.arange(10) * 10.0
    poses[:, :3, :3] = Rotation.from_euler(
        "z", angles[:, None], degrees=True
    ).as_matrix()
    original = poses.copy()
    grasp = np.array([0.0, 0.0, 0.64, 0.64, 0.65, 0.9, 0.9, 0.9, 0.9, 0.9])

    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, prepared.scene, np.eye(4), settings
    )

    correction = np.array([0.03, 0.04, 0])
    np.testing.assert_allclose(meta["correction_cam_m"], correction)
    assert meta["dist_m"] == pytest.approx(0.10)
    assert meta["close_idx"] == 4
    assert meta["effective_close_idx"] == 4
    assert meta["ramp_start"] == 1
    assert assisted_grasp is grasp
    expected_pos = poses[:, :3, 3].copy()
    expected_pos[2:4] += np.array([[7 / 27], [20 / 27]]) * correction
    expected_pos[4:6] = [0.07, 0.04, 0]
    release_weights = np.array([20 / 27, 7 / 27])
    expected_pos[6:8] += release_weights[:, None] * [0.02, 0.04, 0]
    np.testing.assert_allclose(assisted[:, :3, 3], expected_pos)
    angles[5] = angles[4]
    angles[6:8] -= 10 * release_weights
    expected_rot = Rotation.from_euler("z", angles[:, None], degrees=True).as_matrix()
    np.testing.assert_allclose(assisted[:, :3, :3], expected_rot, atol=1e-12)
    np.testing.assert_array_equal(assisted[[0, 1, 8, 9]], poses[[0, 1, 8, 9]])
    np.testing.assert_array_equal(poses, original)

    for horizon in (5, 7):
        truncated, _, _ = _assist_grasp_poses(
            poses[:horizon], grasp[:horizon], prepared.scene, np.eye(4), settings
        )
        np.testing.assert_allclose(truncated, assisted[:horizon], atol=1e-12)


@pytest.mark.parametrize(
    ("target_key", "expected_key", "target_ee"),
    [(None, "plate", [0.03, -0.06, 0.01]), ("bread", "bread", [0.07, 0.0, 0.01])],
)
def test_grasp_assist_target_and_alignment(
    grasp_assist_settings, target_key, expected_key, target_ee
):
    _, prepared, _ = adapter_input()
    scene = prepared.scene
    scene.gripper = 0.5
    scene.objects["bread"].T_in_cam[:3, 3] = [0.06, 0.02, 0.0]
    scene.objects["plate"].T_in_cam[:3, 3] = [0.02, -0.04, 0.0]
    settings = grasp_assist_settings | {
        "target_object_key": target_key,
        "position_gain": 1.0,
        "target_offset_cam_m": [0.01, 0.0, 0.01],
        "max_approach_step_m": None,
        "ramp_from_chunk_start": False,
        "delay_close_for_ramp": False,
        "hold_steps": 0,
        "release_ramp_steps": 1,
    }
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[0, :2, :2] = [[0, -1], [1, 0]]
    T_align = np.eye(4)
    T_align[:3, :3] = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    T_align[0, 3] = 0.02

    grasp = [0.9, 0.9, 0.9]
    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, scene, T_align, settings
    )

    assert meta["target_object_key"] == expected_key
    assert meta["close_idx"] == 0
    assert assisted_grasp is grasp
    target_ee = np.asarray(target_ee)
    np.testing.assert_allclose(
        assisted[:, :3, 3], [target_ee, target_ee / 2, [0, 0, 0]], atol=1e-12
    )
    np.testing.assert_array_equal(assisted[:, :3, :3], poses[:, :3, :3])


@pytest.mark.parametrize(
    ("estimate", "center_local", "target_key", "expected_key", "expected_center", "used"),
    [
        (True, [-0.02, 0.04, 0.0], "bread", "bread", [0.02, 0.0, 0.0], True),
        (True, [-0.02, 0.04, 0.0], None, "bread", [0.02, 0.0, 0.0], True),
        (False, [-0.02, 0.04, 0.0], None, "plate", [0.04, 0.0, 0.0], False),
        (False, [-0.02, 0.04, 0.0], "bread", "bread", [0.06, 0.02, 0.0], False),
        (True, None, "bread", "bread", [0.06, 0.02, 0.0], False),
        (True, [0.0, 0.0, np.nan], "bread", "bread", [0.06, 0.02, 0.0], False),
        (True, [0.0, 0.0], "bread", "bread", [0.06, 0.02, 0.0], False),
    ],
)
def test_grasp_assist_uses_volume_center_for_target_and_nearest_object(
    grasp_assist_settings,
    estimate,
    center_local,
    target_key,
    expected_key,
    expected_center,
    used,
):
    _, prepared, _ = adapter_input()
    scene = prepared.scene
    bread = scene.objects["bread"]
    bread.T_in_cam[:2, :2] = [[0, -1], [1, 0]]
    bread.T_in_cam[:3, 3] = [0.06, 0.02, 0.0]
    if center_local is not None:
        bread.grasp_center_local = np.asarray(center_local, dtype=np.float32)
    bread.grasp_center_info = {"method": "local_support_half_top"}
    scene.objects["plate"].T_in_cam[:3, 3] = [0.04, 0.0, 0.0]
    offset = np.array([0.01, 0.0, 0.01])
    settings = grasp_assist_settings | {
        "estimate_volume_center": estimate,
        "target_object_key": target_key,
        "target_offset_cam_m": offset.tolist(),
    }

    grasp = [0.9]
    assisted, assisted_grasp, meta = _assist_grasp_poses(
        np.eye(4)[None], grasp, scene, np.eye(4), settings
    )

    target_hand = expected_center + offset
    assert meta["target_object_key"] == expected_key
    assert meta["volume_center_used"] is used
    assert meta["volume_center_info"] == (bread.grasp_center_info if used else None)
    assert meta["ramp_start"] == meta["effective_close_idx"] == 0
    assert meta["reached_target"] is True
    assert meta["grasp_delayed"] is False
    assert assisted_grasp is grasp
    np.testing.assert_allclose(meta["target_hand_pos_cam_m"], target_hand, atol=1e-8)
    np.testing.assert_allclose(
        assisted[0, :3, 3], settings["position_gain"] * target_hand, atol=1e-8
    )


@pytest.mark.parametrize(
    ("scene_changes", "settings_changes", "grasp"),
    [
        ({}, {"enabled": False}, 0.9),
        ({"gripper": 0.51}, {}, 0.9),
        ({"latched_object": "bread"}, {}, 0.9),
        ({"objects": {}}, {}, 0.9),
        ({}, {"target_object_key": "missing"}, 0.9),
        ({}, {"trigger_distance_m": 0.05}, 0.9),
        ({}, {}, 0.64),
    ],
)
def test_grasp_assist_skips(grasp_assist_settings, scene_changes, settings_changes, grasp):
    _, prepared, _ = adapter_input()
    prepared.scene.objects["bread"].T_in_cam[0, 3] = 0.10
    prepared.scene.objects["plate"].T_in_cam[0, 3] = 0.12
    scene = replace(prepared.scene, **scene_changes)
    settings = grasp_assist_settings | settings_changes
    poses = np.eye(4)[None]
    original_poses = poses.copy()
    grasp = np.array([grasp], dtype=np.float32)
    original_grasp = grasp.copy()

    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, scene, np.eye(4), settings
    )

    assert assisted is poses
    assert assisted_grasp is grasp
    assert meta is None
    np.testing.assert_array_equal(poses, original_poses)
    np.testing.assert_array_equal(grasp, original_grasp)


@pytest.mark.parametrize("invalid", ["target", "nonfinite", "nonorthogonal", "reflection"])
def test_grasp_assist_skips_unusable_geometry(grasp_assist_settings, invalid):
    _, prepared, _ = adapter_input()
    scene = prepared.scene
    settings = grasp_assist_settings | {"target_object_key": "bread"}
    poses = np.eye(4)[None]
    if invalid == "target":
        scene.objects["bread"].T_in_cam[0, 3] = np.nan
    elif invalid == "nonfinite":
        poses[0, 0, 0] = np.nan
    elif invalid == "nonorthogonal":
        poses[0, 0, 0] = 0.0
    else:
        poses[0, 0, 0] = -1.0
    original_poses = poses.copy()
    grasp = [0.9]

    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, scene, np.eye(4), settings
    )

    assert assisted is poses
    assert assisted_grasp is grasp
    assert meta is None
    np.testing.assert_array_equal(poses, original_poses)
    assert grasp == [0.9]


def test_grasp_assist_truncated_approach_ramp_progresses_before_close(
    grasp_assist_settings,
):
    _, prepared, _ = adapter_input()
    prepared.scene.objects["bread"].T_in_cam[:3, 3] = [0.06, 0.0, 0.0]
    settings = grasp_assist_settings | {
        "target_object_key": "bread",
        "position_gain": 1.0,
        "approach_ramp_steps": 12,
        "max_approach_step_m": None,
        "ramp_from_chunk_start": False,
        "delay_close_for_ramp": False,
        "hold_steps": 0,
        "release_ramp_steps": 0,
    }
    poses = np.tile(np.eye(4), (4, 1, 1))
    grasp = np.array([0.0, 0.9, 0.9, 0.9])

    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, prepared.scene, np.eye(4), settings
    )

    assert meta["close_idx"] == 1
    assert meta["effective_close_idx"] == 1
    assert meta["grasp_delayed"] is False
    assert assisted_grasp is grasp
    np.testing.assert_allclose(assisted[:, 0, 3], [0.03, 0.06, 0.0, 0.0], atol=1e-12)


def test_grasp_assist_caps_added_approach_step(grasp_assist_settings):
    _, prepared, _ = adapter_input()
    prepared.scene.objects["bread"].T_in_cam[0, 3] = 0.10
    settings = grasp_assist_settings | {"target_object_key": "bread", "position_gain": 1.0}
    poses = np.tile(np.eye(4), (50, 1, 1))
    close_idx = 45
    grasp = np.zeros(len(poses))
    grasp[close_idx:] = 0.9

    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, prepared.scene, np.eye(4), settings
    )

    assert meta["ramp_start"] == 0
    assert meta["required_ramp_steps"] == 40
    assert meta["ramp_steps"] == meta["effective_close_idx"] == close_idx
    assert meta["reached_target"] is True and meta["grasp_delayed"] is False
    assert assisted_grasp is grasp
    np.testing.assert_array_equal(assisted[0], poses[0])
    np.testing.assert_allclose(assisted[close_idx, :3, 3], [0.08, 0.0, 0.0], atol=1e-12)
    correction = assisted[: close_idx + 1, :3, 3] - poses[: close_idx + 1, :3, 3]
    step_sizes = np.linalg.norm(np.diff(correction, axis=0), axis=1)
    assert meta["max_added_step_m"] <= 0.003
    assert np.max(step_sizes) <= 0.003 + 1e-12
    assert meta["max_added_step_m"] == pytest.approx(np.max(step_sizes), abs=1e-12)


def test_grasp_assist_delays_closure_and_shifts_lift(grasp_assist_settings):
    _, prepared, _ = adapter_input()
    prepared.scene.objects["bread"].T_in_cam[0, 3] = 0.073
    settings = grasp_assist_settings | {
        "target_object_key": "bread",
        "position_gain": 1.0,
        "hold_steps": 1,
        "release_ramp_steps": 2,
    }
    poses = np.tile(np.eye(4), (50, 1, 1))
    close_idx = 11
    lift = np.arange(1, len(poses) - close_idx)
    poses[close_idx + 1 :, 2, 3] = lift * 0.005
    poses[close_idx + 1 :, :3, :3] = Rotation.from_euler("z", lift, degrees=True).as_matrix()
    grasp = np.full((len(poses), 1), 0.63, dtype=np.float32)
    grasp[close_idx:, 0] = np.linspace(0.9, 0.98, len(poses) - close_idx)
    original_poses = poses.copy()
    original_grasp = grasp.copy()

    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, prepared.scene, np.eye(4), settings
    )

    effective_close = meta["effective_close_idx"]
    assert meta["ramp_start"] == 0
    assert effective_close == meta["required_ramp_steps"] == 37
    assert effective_close > close_idx == meta["close_idx"]
    assert meta["reached_target"] is True and meta["grasp_delayed"] is True
    assert meta["max_added_step_m"] <= 0.003
    waiting = assisted[close_idx : effective_close + 1]
    np.testing.assert_array_equal(waiting[:, 2, 3], 0.0)
    np.testing.assert_array_equal(
        waiting[:, :3, :3],
        np.broadcast_to(poses[close_idx, :3, :3], waiting[:, :3, :3].shape),
    )
    np.testing.assert_allclose(assisted[effective_close, :3, 3], [0.073, 0.0, 0.0])
    shift = effective_close - close_idx
    expected_tail = poses[close_idx + 1 : len(poses) - shift].copy()
    expected_tail[:2, 0, 3] += 0.073 * np.array([20 / 27, 7 / 27])
    np.testing.assert_allclose(assisted[effective_close + 1 :], expected_tail, atol=1e-12)
    assert assisted_grasp is not grasp
    assert assisted_grasp.shape == grasp.shape and assisted_grasp.dtype == grasp.dtype
    assert np.all(assisted_grasp[:effective_close] < settings["grasp_threshold"])
    np.testing.assert_allclose(assisted_grasp[close_idx:effective_close], 0.60)
    np.testing.assert_array_equal(
        assisted_grasp[effective_close:], grasp[close_idx : len(poses) - shift]
    )
    np.testing.assert_array_equal(poses, original_poses)
    np.testing.assert_array_equal(grasp, original_grasp)


@pytest.mark.parametrize("max_step", [0.001, 5e-324])
def test_grasp_assist_suppresses_close_when_chunk_is_too_short(
    grasp_assist_settings, max_step
):
    _, prepared, _ = adapter_input()
    prepared.scene.objects["bread"].T_in_cam[0, 3] = 0.08
    settings = grasp_assist_settings | {
        "target_object_key": "bread",
        "position_gain": 1.0,
        "max_approach_step_m": max_step,
    }
    poses = np.tile(np.eye(4), (50, 1, 1))
    close_idx = 11
    poses[close_idx + 1 :, 2, 3] = 0.05
    grasp = [0.3] * close_idx + [0.9] * (len(poses) - close_idx)
    grasp[-1] = 0.1

    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, prepared.scene, np.eye(4), settings
    )

    assert meta["required_ramp_steps"] > len(poses)
    assert meta["ramp_start"] == 0 and meta["ramp_steps"] == len(poses)
    assert meta["effective_close_idx"] is None
    assert meta["reached_target"] is False and meta["grasp_delayed"] is True
    assert meta["max_added_step_m"] <= max_step
    np.testing.assert_array_equal(assisted[:, 2, 3], 0.0)
    assert np.all(np.abs(np.diff(assisted[:, 0, 3])) <= max_step)
    assert assisted[-1, 0, 3] < 0.08
    assert assisted_grasp.dtype == np.float64 and assisted_grasp.shape == (len(poses),)
    assert np.all(assisted_grasp < settings["grasp_threshold"])
    assert assisted_grasp[-1] == 0.1 and grasp[close_idx] == 0.9


def test_grasp_assist_stays_at_ramp_end_if_closure_cannot_fit(grasp_assist_settings):
    _, prepared, _ = adapter_input()
    prepared.scene.objects["bread"].T_in_cam[0, 3] = 0.004
    settings = grasp_assist_settings | {
        "target_object_key": "bread", "position_gain": 1.0, "approach_ramp_steps": 0
    }
    poses = np.tile(np.eye(4), (4, 1, 1))
    grasp = np.ones(len(poses), dtype=np.int64)

    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, prepared.scene, np.eye(4), settings
    )

    assert meta["required_ramp_steps"] == 2
    assert meta["effective_close_idx"] is None
    assert meta["reached_target"] is False
    np.testing.assert_allclose(assisted[:, 0, 3], [0.0, 0.002, 0.004, 0.004])
    assert assisted_grasp.dtype == np.float64
    np.testing.assert_array_equal(assisted_grasp, 0.0)


def test_grasp_assist_continues_from_measured_position_across_chunks(grasp_assist_settings):
    _, prepared, _ = adapter_input()
    prepared.scene.objects["bread"].T_in_cam[0, 3] = 0.08
    settings = grasp_assist_settings | {"target_object_key": "bread", "position_gain": 1.0}
    first_poses = np.tile(np.eye(4), (50, 1, 1))
    first_grasp = np.zeros(len(first_poses))
    first_grasp[41:] = 0.9
    first, _, first_meta = _assist_grasp_poses(
        first_poses, first_grasp, prepared.scene, np.eye(4), settings
    )
    second_poses = first_poses.copy()
    consumed_steps = 13
    second_poses[:, 0, 3] = first[consumed_steps, 0, 3]
    second_grasp = np.zeros(len(second_poses))
    second_grasp[28:] = 0.9
    second, _, second_meta = _assist_grasp_poses(
        second_poses, second_grasp, prepared.scene, np.eye(4), settings
    )

    assert first_meta["ramp_start"] == second_meta["ramp_start"] == 0
    assert first_meta["close_idx"] == 41 and second_meta["close_idx"] == 28
    assert first_meta["reached_target"] is True and second_meta["reached_target"] is True
    assert second[0, 0, 3] == first[consumed_steps, 0, 3] > 0
    second_close = second_meta["effective_close_idx"]
    positions = np.concatenate((first[:consumed_steps, 0, 3], second[: second_close + 1, 0, 3]))
    steps = np.diff(positions)
    assert np.all((steps > 0.0) & (steps <= 0.003 + 1e-12))
    assert positions[-1] == pytest.approx(0.08)


@pytest.mark.parametrize("legacy", [True, False])
def test_adapter_traces_grasp_assist_after_smoothing(
    grasp_assist_settings, monkeypatch, caplog, legacy
):
    adapter, prepared, grasp = adapter_input()
    target = np.eye(4, dtype=np.float32)
    target[0, 3] = 0.04
    adapter.policy.decode_ee_in_cam.return_value = target
    grasp[1] = 0.9
    prepared.scene.objects["bread"].T_in_cam[0, 3] = 0.10
    adapter.grasp_assist = grasp_assist_settings | {
        "target_object_key": "bread",
        "position_gain": 1.0,
        "approach_ramp_steps": 12,
        "hold_steps": 0,
        "release_ramp_steps": 0,
    }
    if legacy:
        adapter.grasp_assist.update(
            max_approach_step_m=None,
            ramp_from_chunk_start=False,
            delay_close_for_ramp=False,
        )
    adapter.trajectory_smoothing = {"enabled": True, "alpha_pos": 0.5, "alpha_rot": 0.0}
    adapter.policy.prepare_image.return_value = torch.zeros((1, 3, 1, 1))
    trace = Mock()
    trace_arrays = {}

    def capture_output(name, value):
        if name.startswith("output/"):
            trace_arrays[name] = value.copy()

    trace.array.side_effect = capture_output
    monkeypatch.setattr(modeling_humanego, "current_trace", lambda: trace)
    record_done = Mock()
    monkeypatch.setattr(modeling_humanego, "record_done_probability", record_done)
    caplog.set_level("INFO", logger=modeling_humanego.logger.name)

    actions = adapter.predict_action_chunk(prepared).numpy()[0]

    raw = trace_arrays["output/predicted_ee_actions.npy"]
    smoothed = trace_arrays["output/smoothed_ee_actions.npy"]
    assisted = trace_arrays["output/assisted_ee_actions.npy"]
    np.testing.assert_allclose(raw[:3, 0], [0.04, 0.04, 0.04], atol=1e-6)
    np.testing.assert_allclose(smoothed[:3, 0], [0.02, 0.03, 0.035], atol=1e-6)
    np.testing.assert_array_equal(raw[:, -1], grasp[:, 0])
    np.testing.assert_array_equal(smoothed[:, -1], grasp[:, 0])
    np.testing.assert_array_equal(actions, assisted)
    (name, meta), _ = trace.json.call_args
    assert name == "output/grasp_assist.json"
    assert meta["target_object_key"] == "bread"
    assert meta["close_idx"] == 1
    assert meta["dist_m"] == pytest.approx(0.07, abs=1e-6)
    effective_close = meta["effective_close_idx"]
    if legacy:
        assert effective_close == 1
        assert meta["grasp_delayed"] is False
        np.testing.assert_allclose(assisted[:3, 0], [0.055, 0.10, 0.035], atol=1e-6)
        np.testing.assert_array_equal(actions[:, -1], grasp[:, 0])
    else:
        assert effective_close == meta["required_ramp_steps"] > meta["close_idx"]
        assert meta["grasp_delayed"] is True
        assert assisted[0, 0] == smoothed[0, 0]
        assert assisted[effective_close, 0] == pytest.approx(0.10)
        assert np.all(actions[:effective_close, -1] < grasp_assist_settings["grasp_threshold"])
        assert actions[effective_close, -1] == grasp[1, 0]
    assert f"effective_close_step={effective_close} ramp=0..{effective_close}" in caplog.text
    assert f"max_added_step_m={meta['max_added_step_m']:.4f}" in caplog.text
    assert f"grasp_delayed={not legacy}" in caplog.text
    record_done.assert_called_once_with(0.2, None)
