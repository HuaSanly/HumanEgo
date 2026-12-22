"""CPU regression coverage for the real-robot arm modes and mirror geometry."""

from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from lerobot.inference import ExecutionMode
from lerobot.policies import RTCConfig
from lerobot.remote_inference import SessionWorker
from lerobot.remote_inference.codec import decode_message, encode_message
from lerobot.remote_inference.protocol import MessageType
from lerobot_policy_humanego.config import load_config
from lerobot_policy_humanego import modeling_humanego
from lerobot_policy_humanego.configuration_humanego import HumanEgoConfig
from lerobot_policy_humanego.data_types import Observation, PreparedObservation, RobotState
from lerobot_policy_humanego.diagnostics import trace_path
from lerobot_policy_humanego.perception import (
    Perception,
    Segmentation,
    mirror_intrinsics_exact,
    mirror_pose,
    split_mask_by_x,
)
from lerobot_policy_humanego.policy import ICTPolicy
from lerobot_policy_humanego.processor_humanego import HumanEgoProcessor, observation_from_batch
from lerobot_policy_humanego.rendering import canvas_intrinsics, render_scene, render_side_scene
from lerobot_policy_humanego.runtime_logging import LoggedSessionWorker
from lerobot_policy_humanego.server import _artifact_identity, server_config

from test_adapter_boundaries import PARAMS, adapter_input
from test_diagnostics import input_message
from test_geometry_scene import config as calibrated_config, observation, pose


def test_arm_mode_features_and_artifact_identity():
    identities = set()
    for mode, ee, size in (
        ("single_right", "right", 10),
        ("single_left", "left", 10),
        ("bimanual", "bimanual", 20),
    ):
        config = load_config(PARAMS, arm_mode=mode)
        server = server_config(config)
        assert server.semantics == (
            f"humanego.{ee}-ee.left-rectified-optical.m.row-major-rotation6d.continuous-grasp.v1"
        )
        features = {feature.name: feature for feature in server.features}
        for eye in ("left", "right"):
            spec = features[f"observation.images.head_{eye}"]
            assert spec.shape == (480, 640, 3) and spec.dtype == "uint8"
        for spec in (features["observation.state"], server.action_feature):
            assert spec.shape == (size,) and spec.dtype == "float32"
        native = HumanEgoConfig(device="cpu", push_to_hub=False, arm_mode=mode)
        assert native.input_features["observation.state"].shape == (size,)
        assert native.output_features["action"].shape == (size,)
        if mode == "bimanual":
            active = features["observation.arm_active"]
            assert active.shape == (2,) and active.dtype == "float32"
            assert tuple(active.names) == ("right", "left")
            assert native.input_features["observation.arm_active"].shape == (2,)
        else:
            assert "observation.arm_active" not in features
        identities.add(_artifact_identity(config, server, {}, "noise", {}))
    assert len(identities) == 3

    original = _artifact_identity(config, server, {}, "noise", {})
    for key, value in (
        ("split_key", "obj1"),
        ("split_x_ratio", 0.4),
        ("shared_context", False),
        ("split_single_arm", True),
    ):
        changed = replace(config, perception=config.perception | {key: value})
        assert _artifact_identity(changed, server, {}, "noise", {}) != original
    bread = load_config(PARAMS, task="serve_bread", arm_mode="bimanual")
    assert bread.perception["split_key"] == "obj1"


@pytest.mark.parametrize("mode,size", [("single_right", 10), ("single_left", 10), ("bimanual", 20)])
def test_startup_policy_probe_returns_mode_shape(mode, size):
    adapter, _, _ = adapter_input()
    adapter.arm_mode = mode
    adapter.policy.use_region_attn = False
    chunk = adapter.predict_action_chunk({"observation.humanego.startup_probe": True})
    assert chunk.shape == (1, 50, size)
    assert chunk.dtype == torch.float32 and not chunk.any()
    adapter.policy.infer.assert_called_once()


def test_guided_startup_probe_accepts_its_previous_canonical_chunk():
    adapter, _, _ = adapter_input()
    adapter.rtc = {"enabled": True, "mode": "guided"}
    adapter.policy.use_region_attn = False
    adapter.policy.encode_ee_prefix_in_ref.return_value = np.zeros((50, 9), np.float32)
    batch = {"observation.humanego.startup_probe": True}
    previous = adapter.predict_action_chunk(batch)
    adapter.predict_action_chunk(batch, inference_delay=1, prev_chunk_left_over=previous)
    prefix_poses = adapter.policy.encode_ee_prefix_in_ref.call_args.args[0]
    np.testing.assert_array_equal(prefix_poses, np.tile(np.eye(4), (50, 1, 1)))
    assert adapter.policy.infer.call_args.kwargs["rtc_context"]["inference_delay"] == 1


def test_pose_and_pixel_mirroring():
    # Avoid rounding the synthetic integer-pixel projection through float32.
    real = np.eye(4)
    real[:3, 3] = [0.15, 0.03, 1.0]
    real[:3, :3] = Rotation.from_euler("xyz", [12, -31, 44], degrees=True).as_matrix()
    virtual = mirror_pose(real)
    np.testing.assert_array_equal(mirror_pose(virtual), real)
    assert np.linalg.det(virtual[:3, :3]) == pytest.approx(1.0)

    K = np.array([[400.0, 0.0, 300.0], [0.0, 400.0, 230.0], [0.0, 0.0, 1.0]])
    image = np.zeros((480, 640, 3), np.uint8)
    u, v, _ = (K @ real[:3, 3]).astype(int)
    image[v, u] = [11, 22, 33]
    flipped = cv2.flip(image, 1)
    flipped_K = mirror_intrinsics_exact(K, image.shape[1])
    uf, vf, _ = flipped_K @ virtual[:3, 3]
    assert (uf, vf) == (639 - u, v)
    np.testing.assert_array_equal(flipped[int(vf), int(uf)], image[v, u])

    _, prepared, _ = adapter_input()
    rendered, canvas_K = render_side_scene(image, prepared.scene, K, is_flip=True)
    np.testing.assert_array_equal(rendered, render_scene(flipped, prepared.scene, flipped_K))
    np.testing.assert_array_equal(canvas_K, canvas_intrinsics(flipped_K))


def test_multi_instance_segmentation_and_split_mask():
    segmenter = Segmentation.__new__(Segmentation)
    segmenter.threshold = 0.3
    segmenter.sam_precision = "float32"
    segmenter.sam = Mock()
    box = [0.5, 0.5, 0.2, 0.2]
    segmenter._detect = Mock(return_value=[
        ("obj1", torch.tensor([0.8, 0.7]), torch.tensor([box, box])),
        ("obj2", torch.tensor([0.9, 0.8, 0.1]), torch.tensor([box, box, box])),
    ])
    masks = np.zeros((3, 1, 32, 64), bool)
    masks[0, 0, 1:10, 26:38] = True
    masks[1, 0, 18:28, 4:14] = True
    masks[2, 0, 18:28, 48:58] = True
    segmenter.sam.predict.return_value = masks, None, None
    detected = segmenter.segment(
        np.zeros((32, 64, 3), np.uint8), {"obj1": "blue container", "obj2": "red block"},
        multi_instance_keys={"obj2"},
    )
    segmenter.sam.set_image.assert_called_once()
    assert segmenter.sam.predict.call_args.kwargs["box"].shape == (3, 4)
    np.testing.assert_array_equal(detected["obj2"], masks[1:, 0].any(axis=0))
    np.testing.assert_array_equal(detected["obj1"], masks[0, 0])
    noisy = detected["obj2"].astype(np.uint8) * 255
    noisy[0, 0] = 255
    split = split_mask_by_x(noisy, 32)
    np.testing.assert_array_equal(split["right"], masks[2, 0])
    np.testing.assert_array_equal(split["left"], masks[1, 0])
    merged = split_mask_by_x(detected["obj1"], 32)
    assert merged["right"].sum() == merged["left"].sum() == 54


def test_bimanual_scene_initializes_inactive_arm_and_updates_only_active_requests(tmp_path):
    config = calibrated_config()
    config.deployment["arm_mode"] = "bimanual"
    config.deployment["diagnostic_dir"] = str(tmp_path)
    config.perception["object_update_mode"] = "events"
    frame = observation().frame
    shape = frame.left_rgb.shape[:2]
    blue, red_left, red_right = (np.zeros(shape, bool) for _ in range(3))
    blue[210:220, 308:332] = True
    red_left[225:235, 181:201] = True
    red_right[225:235, 440:460] = True
    detected = {"obj1": blue, "obj2": red_left | red_right}

    def segment(rgb, prompts, erase_prompt, object_boxes=None, **kwargs):
        keys = prompts.keys() | (object_boxes or {}).keys()
        return {key: detected[key] for key in keys} | {"arms": np.ones(shape, bool)}

    def points_from_mask(depth, mask):
        y, x = np.nonzero(mask)
        return np.column_stack(((x - 320) / 500, (y - 240) / 500, np.full(len(x), 0.8)))

    def volume_center(depth, mask, points, center, **kwargs):
        return center + [0.02, 0, 0], {
            "offset_cam_m": [0.02, 0, 0],
            "support_normal_cam": [0.6, 0.0, -0.8],
            "support_intercept_m": 0.75,
            "horiz_radius_m": 0.04,
        }

    now = [0.0]
    inpaint = Mock(side_effect=lambda image, mask, protected: image)
    perception = Perception(
        config, segmentation=SimpleNamespace(segment=Mock(side_effect=segment)),
        inpainter=SimpleNamespace(inpaint=inpaint), clock=lambda: now[0],
    )
    perception.stereo.estimate = Mock(return_value=object())
    perception.stereo.points_from_mask = points_from_mask
    perception.stereo.estimate_volume_center = volume_center
    processor = HumanEgoProcessor(config, perception)

    def capture(right_grasp, right_active, left_active):
        return Observation(
            frame,
            robots={"right": RobotState(pose(0.26), right_grasp), "left": RobotState(pose(-0.26), 0.0)},
            arm_active={"right": right_active, "left": left_active},
        )

    first = processor(capture(1.0, True, False))
    assert first.active_sides == ("right",) and set(first.clean_bgrs) == {"right"}
    right, left = first.scenes["right"], first.scenes["left"]
    assert right.latched_object == "obj2" and left.latched_object is None
    assert right.objects["obj1"] is not left.objects["obj1"]
    assert right.reference_anchor is not left.reference_anchor
    assert left.reference_anchor is not left.objects["obj1"]
    for scene in (right, left):
        assert scene.objects["obj1"].T_in_cam[1, 3] == pytest.approx(-0.051)
        assert scene.objects["obj2"].T_in_cam[0, 3] == pytest.approx(0.259)
    lobj = left.objects["obj2"]
    np.testing.assert_allclose(
        lobj.T_in_cam[:3, :3] @ lobj.grasp_center_local, [-0.02, 0, 0], atol=1e-7
    )
    right_info = right.objects["obj1"].grasp_center_info
    left_info = left.objects["obj1"].grasp_center_info
    assert right_info["support_normal_cam"] == [0.6, 0.0, -0.8]
    assert left_info == right_info | {
        "offset_cam_m": [-0.02, 0, 0], "support_normal_cam": [-0.6, 0.0, -0.8],
    }
    right_center = right.objects["obj1"].T_in_cam[:3, 3]
    left_center = left.objects["obj1"].T_in_cam[:3, 3]
    right_height = right_center @ right_info["support_normal_cam"] + right_info["support_intercept_m"]
    left_height = left_center @ left_info["support_normal_cam"] + left_info["support_intercept_m"]
    assert left_height == pytest.approx(right_height)
    perception.segmentation.segment.assert_called_once()
    assert perception.segmentation.segment.call_args.kwargs["multi_instance_keys"] == {"obj2"}
    perception.stereo.estimate.assert_called_once()
    inpaint.assert_called_once()
    assert inpaint.call_args.args[2][red_left | red_right | blue].all()
    (scene_file,) = tmp_path.glob("*/scene.json")
    saved_scene = json.loads(scene_file.read_text())
    assert saved_scene["active_sides"] == ["right"]
    assert set(saved_scene["sides"]) == {"left", "right"}
    assert (scene_file.parent / "render_right_model_canvas.png").is_file()
    assert not (scene_file.parent / "render_left_model_canvas.png").exists()

    detected["obj2"] = red_left
    now[0] = 0.1
    released = processor(capture(0.0, True, True))
    assert released.scenes["right"].relocalization_started == {"obj2": 0.1}
    np.testing.assert_array_equal(released.scenes["left"].objects["obj2"].T_in_cam, lobj.T_in_cam)
    assert released.scenes["left"].last_seen["obj2"] == 0.0
    assert perception.segmentation.segment.call_args.args[1].keys() == {"obj2"}
    assert perception.stereo.estimate.call_count == 2
    assert inpaint.call_count == 2

    now[0] = 2.0
    active_left = processor(capture(0.0, False, True))
    assert active_left.active_sides == ("left",)
    assert active_left.scenes["right"] is released.scenes["right"]
    assert active_left.scenes["right"].relocalization_started == {"obj2": 0.1}
    assert perception.segmentation.segment.call_args.args[1] == {}
    assert perception.segmentation.segment.call_args.kwargs["object_boxes"]["obj2"].shape == (2, 4)
    assert perception.stereo.estimate.call_count == 2
    assert inpaint.call_count == 3


@pytest.mark.parametrize("active", [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)])
def test_bimanual_observation_parses_both_arms_and_validates_inactive_state(active):
    state = torch.tensor([[0.25, 0, 0.8, 1, 0, 0, 1, 0, 0, 0.25,
                           -0.25, 0, 0.8, 1, 0, 0, 1, 0, 0, 0.75]])
    image = torch.zeros((1, 3, 480, 640))
    batch = {
        "observation.state": state,
        "observation.arm_active": torch.tensor([active]),
        "observation.images.head_left": image,
        "observation.images.head_right": image,
    }
    obs = observation_from_batch(batch, "bimanual")
    assert obs.arm_active == dict(zip(("right", "left"), map(bool, active), strict=True))
    assert obs.robots["right"].T_ee_in_cam[0, 3] == 0.25
    assert obs.robots["left"].T_ee_in_cam[0, 3] == -0.25
    assert obs.robots["left"].gripper == 0.75
    inactive = 0 if active[0] == 0.0 else 10
    state[0, inactive + 9] = 1.1
    with pytest.raises(ValueError, match="gripper"):
        observation_from_batch(batch, "bimanual")
    state[0, inactive + 9] = 0.0
    state[0, inactive + 3] = 0.0
    with pytest.raises(ValueError, match=r"SE\(3\)"):
        observation_from_batch(batch, "bimanual")
    batch["observation.arm_active"][0, 0] = 0.5
    with pytest.raises(ValueError, match="arm_active"):
        observation_from_batch(batch, "bimanual")


def test_mirrored_decode_grasp_assist_and_done_in_action_reply(monkeypatch, tmp_path):
    adapter, single, grasp = adapter_input("camera_frame")
    adapter.arm_mode = "bimanual"
    prediction, _ = adapter.policy.infer.return_value
    pos, rot, _ = prediction["right"]
    pos[:] = [0.07, 0.02, 0.8]
    rot[:] = Rotation.from_euler("xyz", [0.3, -0.5, 0.4]).as_matrix()[:, :2].reshape(6)
    grasp[2] = 0.9
    adapter.policy.pos_mean = np.zeros(3)
    adapter.policy.pos_std = np.ones(3)
    adapter.policy.decode_ee_in_cam.side_effect = lambda *args: ICTPolicy.decode_ee_in_cam(
        adapter.policy, *args
    )
    adapter.policy.prepare_image.return_value = torch.zeros((1, 3, 1, 1))
    adapter.policy.noise = torch.zeros((1, 50, 10))
    adapter.policy.compute_anchor_uv.return_value = None
    adapter.trajectory_smoothing = {"enabled": True, "alpha_pos": 0.5, "alpha_rot": 0.5}
    adapter.grasp_assist = load_config(PARAMS).deployment["grasp_assist"] | {
        "enabled": True, "target_object_key": "bread", "position_gain": 1.0,
        "min_approach_steps": 0,
    }
    single.scene.objects["bread"].T_in_cam[:3, 3] = [0.1, 0.02, 0.8]
    single.scene.hand_in_cam[:] = pose(0.01)
    sides = ("right", "left")
    prepared = PreparedObservation(
        single.frame,
        scenes={"right": single.scene, "left": deepcopy(single.scene)},
        clean_bgrs=dict.fromkeys(sides, single.clean_bgr),
        Ks={"right": single.K, "left": mirror_intrinsics_exact(single.K, 640)},
        active_sides=sides,
    )
    worker = LoggedSessionWorker.__new__(LoggedSessionWorker)
    worker.trace_root = tmp_path
    request = input_message()
    request.body["features"]["observation.state"] = np.zeros(20, np.float32)
    request.body["features"]["observation.arm_active"] = np.ones(2, np.float32)

    def execute(self, message):
        actions = adapter.predict_action_chunk(prepared).numpy()[0]
        return message.reply(MessageType.ACTION, {"canonical_actions": actions})

    monkeypatch.setattr(SessionWorker, "_execute", execute)
    adapter.policy.infer.side_effect = [(prediction, 0.8), (prediction, 0.6)]
    reply = decode_message(encode_message(worker._execute(request)))
    assert reply.body["done_prob"] == 0.6
    assert reply.body["done_prob_by_side"] == {"right": 0.8, "left": 0.6}
    assert reply.body["grasp_assisted"] is True
    assert reply.body["grasp_assisted_by_side"] == {"right": True, "left": True}
    actions = reply.body["canonical_actions"]
    assert actions.shape == (50, 20) and actions.dtype == np.float32
    signs = [-1, 1, 1, 1, -1, -1, 1, -1, 1, 1]
    np.testing.assert_allclose(actions[:, 10:], actions[:, :10] * signs, atol=1e-7)
    np.testing.assert_allclose(actions[[0, 2, 3], 0], [0.04, 0.1, 0.10375], atol=1e-7)
    np.testing.assert_array_equal(actions[:, 9], grasp[:, 0])
    assert adapter.policy.compute_anchor_uv.call_args.args[1] is prepared.Ks["left"]
    path = trace_path(tmp_path, request) / "input/arm_active.npy"
    np.testing.assert_array_equal(np.load(path), [1.0, 1.0])

    adapter.policy.infer.side_effect = None
    adapter.policy.infer.return_value = (prediction, 0.3)
    prepared = replace(prepared, active_sides=("left",))
    request.body["features"]["observation.arm_active"][0] = 0.0
    reply = worker._execute(request)
    assert reply.body["done_prob"] == 0.3
    assert reply.body["done_prob_by_side"] == {"right": 0.0, "left": 0.3}
    assert reply.body["grasp_assisted"] is True
    assert reply.body["grasp_assisted_by_side"] == {"right": False, "left": True}
    assert not reply.body["canonical_actions"][:, :10].any()
    assert adapter.policy.infer.call_count == 3

    prepared = replace(prepared, active_sides=())
    request.body["features"]["observation.arm_active"][1] = 0.0
    reply = worker._execute(request)
    assert reply.body["done_prob"] == 0.0
    assert reply.body["done_prob_by_side"] == {"right": 0.0, "left": 0.0}
    assert not reply.body["canonical_actions"].any()
    assert adapter.policy.infer.call_count == 3

    adapter.arm_mode = "single_left"
    prepared = replace(prepared, active_sides=("left",))
    left_only = worker._execute(request).body
    np.testing.assert_array_equal(left_only["canonical_actions"], actions[:, 10:])
    assert left_only["done_prob"] == 0.3 and "done_prob_by_side" not in left_only
    assert left_only["grasp_assisted"] is True and "grasp_assisted_by_side" not in left_only
    adapter.grasp_assist["arms"]["left"]["position_gain"] = 0.5
    override = adapter.predict_action_chunk(prepared).numpy()
    assert override[0, 2, 0] == pytest.approx(-0.08125)


def test_single_left_decodes_and_smooths_with_mirrored_alignment():
    adapter, single, _ = adapter_input("camera_frame")
    adapter.arm_mode = "single_left"
    adapter.T_align = pose(0.03, 0.0, 0.0)
    measured_ee = pose(-0.2)
    single.scene.hand_in_cam[:] = mirror_pose(measured_ee @ adapter.T_align)
    prepared = PreparedObservation(
        single.frame,
        scenes={"left": single.scene},
        clean_bgrs={"left": single.clean_bgr},
        Ks={"left": single.K},
        active_sides=("left",),
    )
    adapter.trajectory_smoothing = {"enabled": True, "alpha_pos": 0.5, "alpha_rot": 0.0}
    predicted_hand = pose(0.37)
    adapter.policy.decode_ee_in_cam.side_effect = (
        lambda pos, rot, ref, align: predicted_hand @ np.linalg.inv(align)
    )
    actions = adapter.predict_action_chunk(prepared).numpy()[0]
    np.testing.assert_array_equal(
        adapter.policy.decode_ee_in_cam.call_args.args[3], mirror_pose(adapter.T_align)
    )
    np.testing.assert_allclose(actions[:2, 0], [-0.3, -0.35], atol=1e-7)


@pytest.mark.parametrize("mode", ["bimanual", "single_left"])
def test_guided_rtc_reencodes_left_prefix_and_isolates_arms(mode, monkeypatch, caplog):
    adapter, single, _ = adapter_input()
    adapter.arm_mode = mode
    adapter.config = HumanEgoConfig(
        device="cpu", push_to_hub=False, arm_mode=mode, rtc_config=RTCConfig(enabled=True),
    )
    adapter.rtc = load_config(PARAMS).deployment["rtc"]
    assert adapter.chunk_inference_spec().modes == (ExecutionMode.CHUNK, ExecutionMode.RTC_GUIDED)
    adapter.T_align = pose(0.03, 0.02, 0.01)
    adapter.T_align[:3, :3] = Rotation.from_euler("y", 0.25).as_matrix()
    single.scene.reference_anchor.T_in_cam[:] = pose(0.1, 0.2, 0.7)
    sides = ("right", "left") if mode == "bimanual" else ("left",)
    prepared = PreparedObservation(
        single.frame,
        scenes={side: deepcopy(single.scene) for side in sides},
        clean_bgrs=dict.fromkeys(sides, single.clean_bgr),
        Ks=dict.fromkeys(sides, single.K),
        active_sides=sides,
    )
    encoder = ICTPolicy.__new__(ICTPolicy)
    encoder.frame_mode = "anchor_frame"
    encoder.pos_mean = np.array([0.1, 0.2, 0.3], np.float32)
    encoder.pos_std = np.array([0.2, 0.3, 0.4], np.float32)
    adapter.policy.encode_ee_prefix_in_ref.side_effect = encoder.encode_ee_prefix_in_ref
    prediction = adapter.policy.infer.return_value

    def infer(*args, rtc_context=None):
        if rtc_context is not None:
            rtc_context["metrics"] = {
                "mean_guidance_norm": 1.0, "max_guidance_norm": 2.0,
                "inference_delay": 4, "effective_horizon": 15, "final_masked_l2": 0.1,
            }
        return prediction

    adapter.policy.infer.side_effect = infer
    real_left = np.repeat(pose(-0.25, 0.1, 0.8)[None], 15, axis=0)
    real_left[:, :3, :3] = Rotation.from_euler("xyz", [0.3, -0.2, 0.1]).as_matrix()
    left_actions = np.concatenate([
        real_left[:, :3, 3], 2 * real_left[:, :3, :2].reshape(-1, 6), np.zeros((15, 1)),
    ], axis=1).astype(np.float32)
    continuation = (
        np.concatenate([np.zeros_like(left_actions), left_actions], axis=1)
        if mode == "bimanual" else left_actions
    )
    monkeypatch.setattr(modeling_humanego, "rtc_request_metadata", lambda: {
        "rtc_prefix_len_by_side": {"right": 0, "left": 15},
        "rtc_delay_by_side": {"right": 0, "left": 4},
        "rtc_prev_assisted_by_side": {"left": True},
    })
    caplog.set_level("INFO", logger=modeling_humanego.logger.name)
    adapter.predict_action_chunk(
        prepared, inference_delay=7, prev_chunk_left_over=torch.from_numpy(continuation),
    )
    calls = adapter.policy.infer.call_args_list
    assert len(calls) == len(sides)
    if mode == "bimanual":
        assert "rtc_context" not in calls[0].kwargs
    context = calls[-1].kwargs["rtc_context"]
    assert context["inference_delay"] == 4 and context["execution_horizon"] == 15
    assert context["prefix_attention_schedule"] == "exp"
    expected_poses = mirror_pose(real_left)
    ref = prepared.scenes["left"].reference_anchor
    expected = encoder.encode_ee_prefix_in_ref(expected_poses, ref, mirror_pose(adapter.T_align))
    np.testing.assert_allclose(context["prefix_9d"], expected, atol=1e-6)
    assert adapter.policy.encode_ee_prefix_in_ref.call_count == 1
    assert "rtc_guided_applied" in caplog.text and "'prev_assisted': True" in caplog.text
