"""Boundary failures use a stub; neural/ODE parity is checked by run_gpu_validation."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch

from lerobot_policy_humanego.data_types import (
    ObjectState,
    PreparedObservation,
    SceneState,
    StereoFrame,
)
from lerobot_policy_humanego import modeling_humanego
from lerobot_policy_humanego.configuration_humanego import HumanEgoConfig
from lerobot_policy_humanego.modeling_humanego import HumanEgoPolicy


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
    adapter.T_align = np.eye(4)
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
    serving = Mock(policy={"noise_seed": 0}, extrinsics={"T_EE_from_hand": np.eye(4)})
    adapter = HumanEgoPolicy(HumanEgoConfig(device="cpu", push_to_hub=False), serving)
    assert adapter.policy is original
    assert adapter.chunk_inference_spec().execution_steps == 50
