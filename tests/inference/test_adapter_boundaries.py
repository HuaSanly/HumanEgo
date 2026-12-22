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
from training.FlowMatchingModel import FlowMatchingModel, _rtc_prefix_weights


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


@pytest.mark.parametrize("schedule,interior", [
    ("zeros", [0.0, 0.0]), ("ones", [1.0, 1.0]),
    ("linear", [2 / 3, 1 / 3]),
    ("exp", [(c * np.expm1(c) / np.expm1(1.0)) for c in (2 / 3, 1 / 3)]),
])
def test_rtc_prefix_weights(schedule, interior):
    weights = _rtc_prefix_weights(schedule, 2, 4, 6, "cpu", torch.float32)
    torch.testing.assert_close(weights, torch.tensor([1.0, 1.0, *interior, 0.0, 0.0], dtype=torch.float32))
    torch.testing.assert_close(
        _rtc_prefix_weights(schedule, 20, 10, 6, "cpu", torch.float32), torch.ones(6)
    )


@torch.no_grad()
def test_guided_ode_reduces_prefix_error_and_masks_non_pose_residuals():
    model = FlowMatchingModel(
        single_hand=True, pred_horizon=6, max_ict=3, img_size=(8, 12), patch_size=4,
        vision_embed_dim=16, num_decoder_layers=2, num_heads=4,
        use_aux_obj_dynamics=True, use_done_in_flow=True,
    ).eval()
    # A constant vector field makes the VJP exactly the masked residual.
    model.head_v.weight.zero_()
    model.head_v.bias.fill_(0.25)
    generator = torch.Generator().manual_seed(42)
    noise = torch.randn(1, 6, model.action_dim, generator=generator)
    target = torch.full_like(noise, 2.0)
    channel_mask = torch.zeros(1, 1, model.action_dim)
    channel_mask[..., :9] = 1.0
    inputs = dict(
        x_rgb=torch.rand(1, 3, 8, 12, generator=generator),
        x_ict=torch.randn(1, 3, model.ict_dim, generator=generator),
        ict_mask=torch.tensor([[True, True, False]]),
        noise=noise, num_inference_steps=20,
    )
    baseline, _ = model.solve_ode_cached(**inputs)
    with patch.object(model, "encode_context", wraps=model.encode_context) as encode:
        guided, done, metrics = model.solve_ode_rtc_guided(
            **inputs, prefix_target=target, channel_mask=channel_mask,
            inference_delay=2, execution_horizon=4,
        )
    assert encode.call_count == 1
    assert done is None
    assert (guided[:, :4, :9] - target[:, :4, :9]).norm() < (
        baseline[:, :4, :9] - target[:, :4, :9]
    ).norm()
    torch.testing.assert_close(guided[..., 9:], baseline[..., 9:])
    torch.testing.assert_close(guided[:, 4:], baseline[:, 4:])
    assert metrics["effective_horizon"] == 4 and metrics["inference_delay"] == 2
    assert 0 < metrics["mean_guidance_norm"] <= metrics["max_guidance_norm"]
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("frame_mode", ["anchor_frame", "camera_frame"])
def test_encode_ee_prefix_in_ref_round_trip(frame_mode):
    policy = ICTPolicy.__new__(ICTPolicy)
    policy.frame_mode = frame_mode
    policy.pos_mean = np.array([0.1, 0.2, -0.3], np.float32)
    policy.pos_std = np.array([0.2, 0.4, 0.6], np.float32)
    anchor_pose = np.eye(4, dtype=np.float32)
    anchor_pose[:3, 3] = [0.2, -0.1, 0.8]
    anchor_pose[:3, :3] = Rotation.from_euler("xyz", [0.1, 0.4, -0.3]).as_matrix()
    anchor = ObjectState(anchor_pose)
    alignment = np.eye(4, dtype=np.float32)
    alignment[:3, 3] = [-0.02, 0.04, 0.03]
    alignment[:3, :3] = Rotation.from_euler("x", 0.6).as_matrix()
    prefix = np.concatenate([
        np.array([[0.5, -0.3, 0.9], [-0.1, 0.2, 1.3]]),
        Rotation.from_euler("xyz", [[0.2, 0.3, 0.4], [0.7, -0.4, -0.1]]).as_matrix()[:, :, :2].reshape(2, 6),
    ], axis=1).astype(np.float32)
    poses = np.stack([
        policy.decode_ee_in_cam(row[:3], row[3:9], anchor, alignment) for row in prefix
    ])
    encoded = policy.encode_ee_prefix_in_ref(poses, anchor, alignment)
    assert encoded.dtype == np.float32
    np.testing.assert_allclose(encoded, prefix, atol=1e-6)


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

    context = {
        "prefix_9d": np.ones((3, 9), np.float32), "inference_delay": 1,
        "execution_horizon": 4, "prefix_attention_schedule": "exp", "max_guidance_weight": 5.0,
    }
    with (
        patch.object(policy.model, "solve_ode_rtc_guided", wraps=policy.model.solve_ode_rtc_guided) as solve,
        torch.inference_mode(),
    ):
        policy.infer(*inputs, rtc_context=context)
    params = solve.call_args.kwargs
    assert params["execution_horizon"] == 3
    assert context["metrics"]["effective_horizon"] == 3
    torch.testing.assert_close(params["prefix_target"][0, :3, :9], torch.ones(3, 9))
    assert not params["prefix_target"][0, 3:].any()
    assert not params["prefix_target"][..., 9:].any()
    assert params["channel_mask"][..., :9].all() and not params["channel_mask"][..., 9:].any()

    for empty in (context | {"prefix_9d": np.empty((0, 9), np.float32)}, context | {"execution_horizon": 0}):
        with patch.object(policy.model, "solve_ode_rtc_guided", side_effect=AssertionError):
            actual, actual_done = policy.infer(*inputs, rtc_context=empty)
        assert "metrics" not in empty
        for a, b in zip(actual["right"], expected["right"], strict=True):
            np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
        assert actual_done == pytest.approx(expected_done, abs=1e-5)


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
    source_task = PARAMS.parent / params["tasks_dir"] / f"{params['task']}.yaml"
    (tmp_path / source_task.name).write_bytes(source_task.read_bytes())
    params["tasks_dir"] = "."
    stereo = params["perception"]["stereo"]
    stereo["config_path"] = str((PARAMS.parent / stereo["config_path"]).resolve())
    for name in ("intrinsics_path", "extrinsics_path"):
        params["camera"][name] = str(PARAMS.parent / params["camera"][name])
    return tmp_path / "params.yaml", params


def test_grasp_assist_config_defaults_and_normalization(grasp_assist_params):
    path, params = grasp_assist_params
    expected_defaults = {
        "enabled": False,
        "estimate_volume_center": True,
        "target_object_key": None,
        "grasp_threshold": 0.65,
        "trigger_distance_m": 0.15,
        "position_gain": 0.8,
        "max_correction_m": 0.08,
        "min_approach_steps": 8,
        "max_approach_step_m": 0.008,
        "hold_steps": 6,
        "arms": {"right": {}, "left": {}},
    }
    assert params["deployment"].pop("grasp_assist") == expected_defaults
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    assert load_config(path).deployment["grasp_assist"] == expected_defaults

    configured = {
        "enabled": True,
        "estimate_volume_center": False,
        "target_object_key": "obj2",
        "trigger_distance_m": 1,
        "position_gain": 1,
        "max_correction_m": 0,
        "min_approach_steps": 0,
        "max_approach_step_m": 0.01,
        "hold_steps": 4,
    }
    params["deployment"]["grasp_assist"] = configured
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    settings = load_config(path).deployment["grasp_assist"]
    assert settings == (expected_defaults | configured)
    assert settings["estimate_volume_center"] is False
    for key in ("trigger_distance_m", "position_gain", "max_correction_m", "max_approach_step_m"):
        assert type(settings[key]) is float


def test_grasp_assist_arm_overrides_are_validated_and_resolved(grasp_assist_params):
    path, params = grasp_assist_params
    settings = params["deployment"]["grasp_assist"]
    settings["arms"] = {
        "right": {"enabled": True, "max_correction_m": 0},
        "left": {"target_object_key": "obj2", "position_gain": 1},
    }
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    configured = load_config(path, arm_mode="bimanual").deployment["grasp_assist"]
    right = grasp_assist_for_side(configured, "right")
    left = grasp_assist_for_side(configured, "left")
    assert right["enabled"] is True and left["enabled"] is False
    assert right["target_object_key"] is None
    assert right["position_gain"] == 0.8
    assert right["max_correction_m"] == 0.0
    assert type(right["max_correction_m"]) is float
    assert left["target_object_key"] == "obj2"
    assert left["position_gain"] == 1.0
    assert type(left["position_gain"]) is float
    assert left["max_correction_m"] == 0.08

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
        ({"min_approach_steps": -1}, "min_approach_steps"),
        ({"min_approach_steps": True}, "min_approach_steps"),
        ({"max_approach_step_m": 0}, "max_approach_step_m"),
        ({"hold_steps": -1}, "hold_steps"),
        ({"hold_steps": False}, "hold_steps"),
    ],
)
def test_invalid_grasp_assist_config(grasp_assist_params, settings, message):
    path, params = grasp_assist_params
    params["deployment"]["grasp_assist"] = settings
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"deployment\.grasp_assist.*{message}"):
        load_config(path)


def test_rtc_config_defaults_validation_and_phase2_guard(grasp_assist_params):
    from lerobot_policy_humanego.config import validate_runtime_config
    from lerobot_policy_humanego.server import server_config

    path, params = grasp_assist_params
    expected_rtc = {
        "enabled": False,
        "mode": "guided",
        "prefix_attention_schedule": "exp",
        "max_guidance_weight": 5.0,
        "execution_horizon": 15,
    }
    assert params["deployment"].pop("rtc") == expected_rtc
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    loaded = load_config(path)
    assert loaded.deployment["rtc"] == expected_rtc
    cfg = server_config(loaded)
    assert cfg.execution.rtc.enabled is False
    assert cfg.execution.rtc.execution_horizon == 15

    params["deployment"]["rtc"] = {"enabled": True, "mode": "guided", "execution_horizon": 12}
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    enabled = load_config(path)
    assert enabled.deployment["rtc"]["enabled"] is True
    assert enabled.deployment["rtc"]["execution_horizon"] == 12
    enabled.policy["num_inference_steps"] = 20
    assert server_config(enabled).execution.supported_modes == ["chunk", "rtc_guided"]
    with patch("lerobot_policy_humanego.config.policy_files", return_value={"fixture": path}):
        validate_runtime_config(enabled)
        enabled.deployment["rtc"]["mode"] = "trained"
        with pytest.raises(ValueError, match="trained.*not yet implemented"):
            validate_runtime_config(enabled)

    for bad, msg in (
        (None, "mapping"),
        ({"extra": 1}, "unknown settings"),
        ({"enabled": 1}, "boolean"),
        ({"mode": "invalid"}, "mode"),
        ({"prefix_attention_schedule": "cosine"}, "prefix_attention_schedule"),
        ({"max_guidance_weight": 0}, "max_guidance_weight"),
        ({"execution_horizon": 0}, "execution_horizon"),
        ({"execution_horizon": 50}, "execution_horizon"),
    ):
        params["deployment"]["rtc"] = bad
        path.write_text(yaml.safe_dump(params), encoding="utf-8")
        with pytest.raises(ValueError, match=rf"deployment\.rtc.*{msg}"):
            load_config(path)


@pytest.mark.parametrize("in_task", [False, True])
@pytest.mark.parametrize("side", [None, "right", "left"])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("target_offset_cam_m", [0.0, 0.0, 0.0]),
        ("approach_ramp_steps", 12),
        ("ramp_from_chunk_start", True),
        ("delay_close_for_ramp", True),
        ("release_ramp_steps", 12),
    ],
)
def test_removed_grasp_assist_keys_are_rejected(grasp_assist_params, in_task, side, key, value):
    path, params = grasp_assist_params
    settings = {key: value}
    section = r"deployment\.grasp_assist"
    if side is not None:
        settings = {"arms": {side: settings}}
        section += rf"\.arms\.{side}"
    if in_task:
        task_path = path.with_name(f"{params['task']}.yaml")
        task = yaml.safe_load(task_path.read_text(encoding="utf-8"))
        task["grasp_assist"] = settings
        task_path.write_text(yaml.safe_dump(task), encoding="utf-8")
    else:
        params["deployment"]["grasp_assist"].update(settings)
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{section} has unknown settings: {key}"):
        load_config(path)


def test_grasp_assist_ramps_by_arc_length_and_keeps_correction_after_close(grasp_assist_settings):
    _, prepared, _ = adapter_input()
    scene = prepared.scene
    scene.objects["bread"].T_in_cam[:3, 3] = [0.05, 0.03, 0.1]
    settings = grasp_assist_settings | {
        "target_object_key": "bread",
        "max_correction_m": 0.04,
        "min_approach_steps": 0,
    }
    poses = np.tile(np.eye(4), (6, 1, 1))
    poses[:, :3, :3] = Rotation.from_euler(
        "z", [[0], [10], [20], [30], [45], [60]], degrees=True
    ).as_matrix()
    poses[:, :3, 3] = [
        [0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0],
        [0.01, 0.03, 0.0],
        [0.05, 0.03, 0.0],
        [0.06, 0.04, 0.01],
        [0.08, 0.02, 0.03],
    ]
    grasp = np.array([0.1, 0.2, 0.4, 0.65, 0.9, 0.1])[:, None]
    original_poses = poses.copy()
    original_grasp = grasp.copy()

    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, scene, np.eye(4), settings
    )

    assert meta["close_idx"] == 3
    assert meta["approach_arc_length_m"] == pytest.approx(0.08)
    assert meta["dist_m"] == pytest.approx(0.1)
    np.testing.assert_allclose(meta["correction_cam_m"], [0.0, 0.0, 0.04])
    delta = assisted[:, :3, 3] - poses[:, :3, 3]
    # Cumulative approach lengths of 0, 0.01, 0.04 and 0.08 m.
    expected_weights = np.array([0.0, 0.04296875, 0.5, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(
        delta, expected_weights[:, None] * [0.0, 0.0, 0.04], atol=1e-12
    )
    np.testing.assert_array_equal(assisted[0], poses[0])
    np.testing.assert_array_equal(assisted[:, :3, :3], poses[:, :3, :3])
    np.testing.assert_array_equal(poses, original_poses)
    assert assisted_grasp is grasp
    np.testing.assert_array_equal(grasp, original_grasp)


@pytest.mark.parametrize(
    ("target_key", "expected_key", "target_ee"),
    [(None, "plate", [0.02, -0.06, 0.0]), ("bread", "bread", [0.06, 0.0, 0.0])],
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
        "min_approach_steps": 0,
    }
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[0, :2, :2] = [[0, -1], [1, 0]]
    poses[1:, :3, 3] = [[0.0, 0.0, 0.05], [0.02, 0.0, 0.09]]
    T_align = np.eye(4)
    T_align[:3, :3] = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    T_align[0, 3] = 0.02

    grasp = [0.9, 0.9, 0.9]
    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, scene, T_align, settings
    )

    assert meta["target_object_key"] == expected_key
    assert meta["close_idx"] == 0
    assert meta["approach_arc_length_m"] == 0.0
    assert assisted_grasp is grasp
    np.testing.assert_allclose(assisted[:, :3, 3], poses[:, :3, 3] + target_ee, atol=1e-12)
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
    settings = grasp_assist_settings | {
        "estimate_volume_center": estimate,
        "target_object_key": target_key,
    }

    grasp = [0.9]
    assisted, assisted_grasp, meta = _assist_grasp_poses(
        np.eye(4)[None], grasp, scene, np.eye(4), settings
    )

    assert meta["target_object_key"] == expected_key
    assert meta["volume_center_used"] is used
    assert meta["volume_center_info"] == (bread.grasp_center_info if used else None)
    assert assisted_grasp is grasp
    np.testing.assert_allclose(meta["target_hand_pos_cam_m"], expected_center, atol=1e-8)
    np.testing.assert_allclose(
        assisted[0, :3, 3], settings["position_gain"] * np.asarray(expected_center), atol=1e-8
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


@pytest.mark.parametrize("motion", [0.0, 1e-5])
def test_grasp_assist_near_stationary_approach_uses_step_progress(grasp_assist_settings, motion):
    _, prepared, _ = adapter_input()
    scene = prepared.scene
    scene.objects["bread"].T_in_cam[:3, 3] = [5 * motion, 0.0, 0.06]
    settings = grasp_assist_settings | {
        "target_object_key": "bread",
        "position_gain": 1.0,
        "min_approach_steps": 0,
    }
    poses = np.tile(np.eye(4), (4, 1, 1))
    poses[:, 0, 3] = [0.0, motion, 5 * motion, 0.01]
    grasp = np.array([0.1, 0.2, 0.9, 0.1])

    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, scene, np.eye(4), settings
    )

    assert meta["close_idx"] == 2
    assert meta["approach_arc_length_m"] == pytest.approx(5 * motion)
    np.testing.assert_allclose(assisted[:, 2, 3], [0.0, 0.03, 0.06, 0.06])
    np.testing.assert_array_equal(assisted[:, :2, 3], poses[:, :2, 3])
    assert assisted_grasp is grasp


def test_adapter_traces_grasp_assist_after_smoothing(grasp_assist_settings, monkeypatch, caplog):
    adapter, prepared, grasp = adapter_input()
    target = np.eye(4, dtype=np.float32)
    target[0, 3] = 0.04
    adapter.policy.decode_ee_in_cam.return_value = target
    grasp[1] = 0.9
    prepared.scene.objects["bread"].T_in_cam[0, 3] = 0.10
    adapter.grasp_assist = grasp_assist_settings | {
        "target_object_key": "bread",
        "position_gain": 1.0,
        "min_approach_steps": 0,
    }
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
    record_assisted = Mock()
    monkeypatch.setattr(modeling_humanego, "record_done_probability", record_done)
    monkeypatch.setattr(modeling_humanego, "record_grasp_assisted", record_assisted)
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
    assert meta["effective_close_idx"] == 1
    assert meta["ramp_delayed"] is False
    assert meta["dist_m"] == pytest.approx(0.07, abs=1e-6)
    assert meta["approach_arc_length_m"] == pytest.approx(0.01, abs=1e-6)
    np.testing.assert_allclose(assisted[:3, 0], [0.02, 0.10, 0.105], atol=1e-6)
    np.testing.assert_allclose(assisted[1:, 0] - smoothed[1:, 0], 0.07, atol=1e-6)
    np.testing.assert_array_equal(assisted[:, 3:], smoothed[:, 3:])
    assert "close_step=1 effective_close_step=1 ramp_delayed=False approach_arc_length_m=0.0100 dist_m=0.0700" in caplog.text
    record_done.assert_called_once_with(0.2, None)
    record_assisted.assert_called_once_with(True, None)


def test_grasp_assist_delays_early_close_with_smooth_ramp_and_hold(grasp_assist_settings):
    _, prepared, _ = adapter_input()
    scene = prepared.scene
    scene.objects["bread"].T_in_cam[:3, 3] = [0.0, 0.0, 0.048]
    settings = grasp_assist_settings | {
        "target_object_key": "bread",
        "position_gain": 1.0,
        "min_approach_steps": 8,
        "max_approach_step_m": 0.008,
        "hold_steps": 6,
    }
    poses = np.tile(np.eye(4), (50, 1, 1))
    # Simulate a policy that closes on step 1 and lifts immediately after.
    poses[2:, 2, 3] = -0.05
    grasp = np.full((50, 1), 0.9, dtype=np.float32)
    grasp[0, 0] = 0.2

    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, scene, np.eye(4), settings
    )

    assert meta["close_idx"] == 1
    assert meta["ramp_delayed"] is True
    assert meta["effective_close_idx"] == 8
    assert meta["hold_end_idx"] == 14
    # Smooth approach from z=0 to z=0.048 over steps 0..8 without sudden jumps.
    assert assisted[0, 2, 3] == pytest.approx(0.0)
    assert assisted[8, 2, 3] == pytest.approx(0.048)
    step_deltas = np.linalg.norm(np.diff(assisted[:9, :3, 3], axis=0), axis=1)
    assert float(step_deltas.max()) < 0.012
    # Pose held at target across [8, 14) while gripper closes.
    np.testing.assert_allclose(assisted[8:14, 2, 3], 0.048)
    assert float(assisted_grasp[:8].max()) <= 0.35
    np.testing.assert_allclose(assisted_grasp[8:14, 0], 0.9)
    # Post-hold trajectory continues from shifted lift.
    np.testing.assert_allclose(assisted[14, 2, 3], -0.05 + 0.048)


@pytest.mark.parametrize("close_step", [5, 16])
def test_grasp_assist_rtc_delay_preserves_executing_prefix(grasp_assist_settings, close_step):
    _, prepared, _ = adapter_input()
    prepared.scene.objects["bread"].T_in_cam[:3, 3] = [0, 0, 0.048]
    poses = np.tile(np.eye(4), (50, 1, 1))
    poses[:4, 0, 3] = np.arange(4) * 0.001
    grasp = np.full((50, 1), 0.2, np.float32)
    grasp[1] = 0.9  # A closing step already in the executing prefix must be ignored.
    grasp[close_step:] = 0.9
    settings = grasp_assist_settings | {"target_object_key": "bread", "position_gain": 1.0}
    assisted, assisted_grasp, meta = _assist_grasp_poses(
        poses, grasp, prepared.scene, np.eye(4), settings, rtc_delay=4,
    )
    np.testing.assert_array_equal(assisted[:5], poses[:5])
    np.testing.assert_array_equal(assisted_grasp[:4], grasp[:4])
    assert meta["rtc_delay"] == 4 and meta["close_idx"] == close_step
    effective_close = meta["effective_close_idx"]
    assert effective_close == max(12, close_step)
    np.testing.assert_allclose(assisted[effective_close, 2, 3], 0.048)
    assert np.diff(assisted[4:effective_close + 1, 2, 3]).max() < 0.012


def test_rtc_hook_rejects_trained_rtc():
    adapter, prepared, _ = adapter_input()
    adapter.rtc = {"enabled": False, "mode": "trained"}
    with pytest.raises(NotImplementedError, match="Trained RTC"):
        adapter.predict_action_chunk(prepared, rtc_context={"inference_delay": 4})
