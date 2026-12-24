from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from lerobot_policy_humanego.config import load_config, validate_runtime_config
from lerobot_policy_humanego.data_types import (
    ObjectState,
    Observation,
    RobotState,
    StereoFrame,
)
from lerobot_policy_humanego.perception import Perception
from lerobot_policy_humanego.rendering import gripper_points, render_scene
from lerobot_policy_humanego.stereo import StereoDepthEstimator, StereoDepthResult

ROOT = Path(__file__).resolve().parents[2]


def config():
    cfg = load_config(ROOT / "cfg/inference/params.yaml")
    cfg.perception["object_update_mode"] = "continuous"
    K = [[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]]
    cfg.intrinsics.update(left={"K": K}, right={"K": K})
    T = np.eye(4)
    T[0, 3] = 0.064
    cfg.extrinsics.update(
        T_left_from_right=T.tolist(), T_EE_from_hand=np.eye(4).tolist()
    )
    return cfg


def pose(x=0, y=0, z=0.8):
    T = np.eye(4, dtype=np.float32)
    T[:3, 3] = [x, y, z]
    return T


def observation(x=0, gripper=0):
    image = np.zeros((480, 640, 3), np.uint8)
    return Observation(StereoFrame(image, image), RobotState(pose(x), gripper))


def test_batched_sam_keeps_arm_union_separate_from_protected_objects():
    from unittest.mock import Mock
    from lerobot_policy_humanego.perception import Segmentation

    engine = Segmentation.__new__(Segmentation)
    engine.sam_precision = "float32"
    engine.threshold = 0.3
    engine.sam = Mock()
    # Two arm boxes plus the projected object; each must remain independent.
    masks = np.zeros((3, 1, 8, 8), bool)
    masks[0, 0, :2, :2] = True
    masks[1, 0, -2:, -2:] = True
    masks[2, 0, 3:5, 3:5] = True
    engine.sam.predict.return_value = masks, None, None
    import torch

    engine._detect = lambda *args: iter(
        [
            (
                "arms",
                torch.tensor([0.9, 0.8]),
                torch.tensor([[0.1, 0.1, 0.2, 0.2], [0.9, 0.9, 0.2, 0.2]]),
            )
        ]
    )
    result = engine.segment(
        np.zeros((8, 8, 3), np.uint8),
        {},
        "arms",
        object_boxes={"obj1": np.array([3, 3, 5, 5]), "obj2": None},
    )
    engine.sam.set_image.assert_called_once()
    engine.sam.predict.assert_called_once()
    np.testing.assert_array_equal(result["arms"], masks[:2, 0].any(0))
    np.testing.assert_array_equal(result["obj1"], masks[2, 0])
    assert not result["obj2"].any()
    assert not (result["arms"] & result["obj1"]).any()


def test_joint_dino_captions_over_text_limit_use_separate_forwards():
    from types import SimpleNamespace
    from unittest.mock import Mock
    import torch
    from lerobot_policy_humanego.perception import Segmentation

    class Batch(dict):
        def to(self, device):
            return self

    class Processor:
        def __init__(self):
            self.images_prepared = 0

        def tokenizer(self, text):
            return {"input_ids": text.split()}

        def __call__(self, *, images, text, return_tensors):
            self.images_prepared += images is not None
            return Batch(pixel_values=torch.zeros(1), pixel_mask=torch.ones(1))

    engine = Segmentation.__new__(Segmentation)
    engine.joint_object_detection = True
    engine.dino_precision, engine.device = "float32", "cpu"
    engine.processor = Processor()
    engine.model = Mock(
        config=SimpleNamespace(max_text_len=256),
        return_value=SimpleNamespace(
            logits=torch.zeros(1, 1, 256), pred_boxes=torch.zeros(1, 1, 4)
        ),
    )
    detections = list(
        engine._detect(
            np.zeros((8, 8, 3), np.uint8),
            {"obj1": "blue " * 132, "obj2": "red " * 132, "arms": "arms ."},
        )
    )
    assert [key for key, *_ in detections] == ["obj1", "obj2", "arms"]
    assert engine.model.call_count == 3
    assert engine.processor.images_prepared == 1


@pytest.mark.parametrize("has_box", [False, True])
def test_segmentation_without_arm_prompt_only_detects_objects(has_box):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import torch
    from lerobot_policy_humanego.perception import Segmentation

    engine = Segmentation.__new__(Segmentation)
    engine.joint_object_detection = True
    engine.dino_precision = engine.sam_precision = "float32"
    engine.device = "cpu"
    engine.threshold = 0.3
    engine.processor = Mock()
    engine.processor.return_value.to.return_value = {
        "pixel_values": torch.zeros(1),
        "pixel_mask": torch.ones(1),
    }
    engine.model = Mock(
        return_value=SimpleNamespace(
            logits=torch.tensor([[[10.0 if has_box else -10.0]]]),
            pred_boxes=torch.tensor([[[0.5, 0.5, 0.4, 0.4]]]),
        )
    )
    engine.sam = Mock()
    engine.sam.predict.return_value = np.ones((1, 1, 8, 8), bool), None, None

    rgb = np.zeros((8, 8, 3), np.uint8)
    masks = engine.segment(rgb, {"obj1": "blue"}, None)
    assert set(masks) == {"obj1"}
    assert bool(masks["obj1"].any()) is has_box
    assert engine.processor.call_args.kwargs["text"] == "blue . "
    engine.model.assert_called_once()
    if has_box:
        engine.sam.set_image.assert_called_once_with(rgb)
        engine.sam.predict.assert_called_once()
    else:
        engine.sam.set_image.assert_not_called()
        engine.sam.predict.assert_not_called()


def test_segmentation_without_prompts_or_boxes_skips_dino_and_sam():
    from unittest.mock import Mock, patch
    from lerobot_policy_humanego.perception import Segmentation

    engine = Segmentation.__new__(Segmentation)
    engine.joint_object_detection = True
    engine.processor = Mock()
    engine.model = Mock()
    engine.sam = Mock()
    rgb = np.zeros((8, 8, 3), np.uint8)

    with patch("PIL.Image.fromarray") as to_pil:
        assert engine.segment(rgb, {}) == {}
        assert list(engine._detect(rgb, {})) == []
        masks = engine.segment(rgb, {}, object_boxes={"obj1": np.empty((0, 4))})
        assert not masks["obj1"].any()
    to_pil.assert_not_called()
    engine.processor.assert_not_called()
    engine.model.assert_not_called()
    engine.sam.set_image.assert_not_called()
    engine.sam.predict.assert_not_called()


def test_metric_stereo_and_reverse_consistency():
    cfg = config()
    cfg.perception["stereo"].update(
        backend="sgbm", sgbm={"num_disparities": 128, "infer_scale": 1.0}
    )
    estimator = StereoDepthEstimator(cfg)
    rng = np.random.default_rng(91)
    left = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    right = np.zeros_like(left)
    right[:, :-24] = left[:, 24:]
    result = estimator.estimate(StereoFrame(left, right))
    center = result.depth_m[30:-30, 150:490]
    assert np.isfinite(center).mean() > 0.9
    assert np.nanmedian(center) == pytest.approx(400 * 0.064 / 24, rel=0.01)
    assert not result.valid_mask[:, :24].any()
    broken = estimator.estimate(
        StereoFrame(left, rng.integers(0, 256, left.shape, dtype=np.uint8))
    )
    assert broken.valid_mask.mean() < 0.15
    mask = np.zeros((480, 640), bool)
    mask[150:330, 220:430] = True
    pts = estimator.points_from_mask(result, mask)
    assert len(pts) >= 8
    assert np.max(np.abs(pts[:, 2] - 400 * 0.064 / 24)) < 0.01


def test_stereo_uses_training_depth_on_rectified_grid_and_reuses_matcher(monkeypatch):
    from unittest.mock import Mock
    from preprocess_stereo.StereoDepth import estimate_stereo_depth_mm, decode_depth_mm

    cfg = config()
    settings = cfg.perception["stereo"]
    assert settings["backend"] == "foundation_stereo"
    assert not settings["fallback_to_sgbm"]
    assert settings["foundation_stereo"]["valid_iters"] == 16
    assert settings["foundation_stereo"]["infer_scale"] == 0.5
    matcher = Mock()
    # A 0.13 m point distinguishes the shared 0.12 m limit from the old 0.15 m one.
    disp = np.array([[25.6 / 0.13, 25.6 / 0.5326, 9, np.nan, 0, 24]], np.float32)
    mask = np.array([[True, True, True, True, True, False]])
    matcher.predict_disparity.return_value = disp, mask
    factory = Mock(return_value=matcher)
    monkeypatch.setattr("lerobot_policy_humanego.stereo.create_stereo_matcher", factory)
    frame = StereoFrame(np.zeros((1, 6, 3), np.uint8), np.ones((1, 6, 3), np.uint8))
    _, mm = estimate_stereo_depth_mm(matcher, frame.left_rgb, frame.right_rgb, 25.6, settings)
    np.testing.assert_array_equal(mm, [[130, 533, 0, 0, 0, 0]])
    estimator = StereoDepthEstimator(cfg)
    for _ in range(2):
        result = estimator.estimate(frame)
        np.testing.assert_array_equal(result.valid_mask, mm != 0)
        np.testing.assert_array_equal(np.nan_to_num(result.depth_m), decode_depth_mm(mm))
        assert np.isnan(result.depth_m[~result.valid_mask]).all()
        assert matcher.predict_disparity.call_args.args[0] is frame.left_rgb
        assert matcher.predict_disparity.call_args.args[1] is frame.right_rgb
    factory.assert_called_once_with(settings)


def tilted_cube_depth(estimator, support_height):
    """Project a cube's square top and its parallel support into the depth image."""
    y, x = np.indices((480, 640))
    fx, fy = estimator.K[0, 0], estimator.K[1, 1]
    cx, cy = estimator.K[0, 2], estimator.K[1, 2]
    rays = np.stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(x)), axis=-1)
    normal = np.array([0.0, -0.6, -0.8])
    top_center = np.array([0.0, 0.0, 0.8])
    top_intercept = -float(top_center @ normal)
    support_intercept = top_intercept + support_height
    ray_dot = rays @ normal
    top_depth = -top_intercept / ray_dot
    top_points = rays * top_depth[..., None]
    top_offsets = top_points - top_center
    mask = (np.abs(top_offsets[..., 0]) <= 0.017) & (
        np.abs(top_offsets @ [0.0, 0.8, -0.6]) <= 0.017
    )
    depth_m = np.where(mask, top_depth, -support_intercept / ray_dot).astype(np.float32)
    depth = StereoDepthResult(
        estimator.focal_baseline / depth_m, depth_m, np.ones_like(mask)
    )
    return depth, mask, top_points[mask], normal, support_intercept


@pytest.mark.parametrize("support_height", [0.034, 0.012])
def test_volume_center_uses_half_top_with_support_clearance(support_height):
    estimator = StereoDepthEstimator(config())
    depth, mask, points, normal, intercept = tilted_cube_depth(estimator, support_height)
    surface_center = points.mean(axis=0)

    center, info = estimator.estimate_volume_center(depth, mask, points, surface_center)

    assert info["method"] == "local_support_half_top"
    assert info["h_top_m"] == pytest.approx(support_height, abs=1e-6)
    np.testing.assert_allclose(info["support_normal_cam"], normal, atol=1e-6)
    assert info["support_intercept_m"] == pytest.approx(intercept, abs=1e-6)
    assert 0.012 < info["horiz_radius_m"] < 0.025
    height = center @ normal + intercept
    assert height == pytest.approx(max(support_height / 2, 0.008), abs=1e-6)
    assert height >= 0.008 - 1e-6
    assert height < surface_center @ normal + intercept
    horizontal_offset = center - surface_center + info["down_shift_m"] * normal
    # Synthetic depth is float32, including the subtraction of the support height.
    assert np.linalg.norm(horizontal_offset) == pytest.approx(0.20 * support_height, abs=1e-8)
    assert horizontal_offset @ normal == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("support_height", [0.0, 0.080], ids=["edge-bleed", "drop-off"])
def test_volume_center_rejects_implausible_support_heights(support_height):
    estimator = StereoDepthEstimator(config())
    depth, mask, points, normal, _ = tilted_cube_depth(estimator, support_height)
    surface_center = points.mean(axis=0)

    center, info = estimator.estimate_volume_center(depth, mask, points, surface_center)

    assert info["method"] == "bbox_ray_fallback"
    assert info["fallback_reason"] == "support_height_out_of_range"
    assert info["h_top_m"] == pytest.approx(support_height, abs=1e-6)
    assert {"support_normal_cam", "support_intercept_m", "horiz_radius_m"}.isdisjoint(info)
    if support_height:
        assert info["h_top_m"] > 2.0 * info["w_min_m"]
    ray = surface_center / np.linalg.norm(surface_center)
    shift = min(0.40 * info["w_min_m"], 0.025)
    assert info["ray_shift_m"] == pytest.approx(shift)
    np.testing.assert_allclose(center - surface_center, shift * ray, atol=1e-12)
    assert (center - surface_center) @ normal > -0.025


def test_locate_adds_volume_center_without_changing_policy_geometry():
    from unittest.mock import Mock, patch

    p = Perception(config(), segmentation=Mock(), inpainter=object())
    depth, mask, surface_points, normal, intercept = tilted_cube_depth(p.stereo, 0.034)
    key = p.model_anchor_key
    points = {key: surface_points}
    baseline = p._locate(points)[key]
    assert baseline.grasp_center_local is None
    assert baseline.grasp_center_info is None

    other = next(object_key for object_key in p.object_keys if object_key != key)
    arms = np.zeros_like(mask)
    arms[200:230, 270:300] = True
    other_mask = np.zeros_like(mask)
    other_mask[250:260, 340:350] = True
    p.segmentation.segment.return_value = {key: mask, other: other_mask, "arms": arms}
    p.stereo.estimate = Mock(return_value=depth)
    p.stereo.points_from_mask = Mock(return_value=surface_points)
    observed = p.observe(observation(), object_keys=(key,))
    assert observed[key] is surface_points
    assert p._last_depth is depth
    with patch.object(
        p.stereo, "estimate_volume_center", wraps=p.stereo.estimate_volume_center
    ) as estimate:
        obj = p._locate(observed)[key]
    np.testing.assert_array_equal(
        estimate.call_args.kwargs["exclude_mask"], mask | other_mask | arms
    )
    np.testing.assert_array_equal(obj.T_in_cam[:3, 3], baseline.T_in_cam[:3, 3])
    np.testing.assert_allclose(obj.T_in_cam, baseline.T_in_cam, atol=1e-5)
    np.testing.assert_allclose(obj.kpts_local, baseline.kpts_local, atol=1e-5)
    assert obj.grasp_center_info["method"] == "local_support_half_top"
    assert obj.grasp_center_local.shape == (3,)
    assert obj.grasp_center_local.dtype == np.float32
    center_cam = obj.T_in_cam[:3, :3] @ obj.grasp_center_local + obj.T_in_cam[:3, 3]
    assert center_cam @ normal + intercept == pytest.approx(0.017, abs=1e-6)


@pytest.mark.parametrize("field", ["direction", "rotation", "units", "intrinsics"])
def test_rejects_wrong_rectification(field):
    cfg = config()
    if field == "direction":
        cfg.extrinsics["T_left_from_right"][0][3] *= -1
    if field == "rotation":
        cfg.extrinsics["T_left_from_right"][0][0] = 0
    if field == "units":
        cfg.extrinsics["translation_unit"] = "mm"
    if field == "intrinsics":
        cfg.intrinsics["right"]["K"] = np.eye(3).tolist()
    with pytest.raises(ValueError):
        validate_runtime_config(cfg)


class EmptyEngine:
    def inpaint(self, *args):
        raise AssertionError("Empty mask must skip LaMa")


def scene_perception(placement_key="obj1"):
    now = [0.0]
    cfg = config()
    cfg.perception["anchor_key"] = placement_key
    perception = Perception(
        cfg, segmentation=object(), inpainter=EmptyEngine(), clock=lambda: now[0]
    )
    objects = {
        "obj1": ObjectState(pose(-0.3), np.zeros((8, 3), np.float32)),
        "obj2": ObjectState(pose(0), np.zeros((8, 3), np.float32)),
    }
    perception.observe = lambda obs: {}
    perception._locate = lambda pts, existing=None: deepcopy(objects)
    return perception, objects, now


def test_scene_initialization_requires_both_objects():
    p, objects, _ = scene_perception()
    del objects["obj2"]
    with pytest.raises(ValueError, match="obj2"):
        p.initialize_scene(observation())


def test_moving_objects_fixed_reference_grasp_occlusion_release_expiry():
    p, objects, now = scene_perception()
    scene = p.initialize_scene(observation())
    fixed = scene.reference_anchor.T_in_cam.copy()
    now[0] = 0.1
    objects["obj1"].T_in_cam = pose(-0.2)
    scene = p.update_scene(observation(), scene)
    assert scene.objects["obj1"].T_in_cam[0, 3] == pytest.approx(-0.2)
    np.testing.assert_array_equal(fixed, scene.reference_anchor.T_in_cam)
    now[0] = 0.2
    scene = p.update_scene(observation(gripper=1), scene)
    assert scene.latched_object == "obj2"
    del objects["obj2"]
    now[0] = 0.4
    scene = p.update_scene(observation(x=0.12, gripper=1), scene)
    assert scene.objects["obj2"].T_in_cam[0, 3] == pytest.approx(0.12)
    now[0] = 0.6
    scene = p.update_scene(observation(x=0.18, gripper=0), scene)
    assert scene.latched_object is None
    assert scene.objects["obj2"].T_in_cam[0, 3] == pytest.approx(0.18)
    now[0] = 1.7
    with pytest.raises(ValueError, match="obj2.*expired"):
        p.update_scene(observation(), scene)
    # A failed update cannot mutate the last valid scene/reference.
    np.testing.assert_array_equal(fixed, scene.reference_anchor.T_in_cam)
    objects["obj2"] = ObjectState(pose(0.25))
    now[0] = 1.8
    scene = p.update_scene(observation(), scene)
    assert scene.objects["obj2"].T_in_cam[0, 3] == pytest.approx(0.25)


def test_non_grasped_anchor_can_never_latch():
    p, objects, _ = scene_perception()
    scene = p.initialize_scene(observation(x=-0.3, gripper=1))
    assert scene.latched_object is None


def test_placement_key_can_differ_from_model_anchor():
    p, _, now = scene_perception(placement_key="obj2")
    scene = p.initialize_scene(observation(gripper=1))
    assert scene.model_anchor_key == "obj1"
    assert scene.latched_object is None
    fixed = scene.reference_anchor.T_in_cam.copy()
    now[0] = 0.1
    scene = p.update_scene(observation(x=-0.3, gripper=1), scene)
    assert scene.latched_object == "obj1"
    now[0] = 0.2
    scene = p.update_scene(observation(x=-0.2, gripper=1), scene)
    assert scene.objects["obj1"].T_in_cam[0, 3] == pytest.approx(-0.2)
    np.testing.assert_array_equal(scene.reference_anchor.T_in_cam, fixed)


def test_empty_arm_mask_and_render_axis():
    p, _, _ = scene_perception()
    scene = p.initialize_scene(observation())
    p.masks = {key: np.zeros((480, 640), bool) for key in ["obj1", "obj2", "arms"]}
    image = p.erase_arms(observation().frame)
    assert p.diagnostics["inpainting"] == "empty_mask"
    render = render_scene(image, scene, p.stereo.K)
    assert render.shape == (1232, 1624, 3)
    points = np.asarray([pt for pt, _ in gripper_points(0)])
    assert points[:, 1].min() == pytest.approx(-0.16)
    assert points[:, 1].max() == 0
    assert np.all(points[:, 2] == 0)


def test_render_matches_training_segments_and_point_order():
    from preprocess.VisualKpts import VisualKptsEngine, interpolate_bgr
    from lerobot_policy_humanego.rendering import canvas_intrinsics

    engine = VisualKptsEngine(str(ROOT / "cfg/preprocess/base/VisualKpts.yaml"))
    p, _, _ = scene_perception()
    scene = p.initialize_scene(observation())
    K = canvas_intrinsics(p.stereo.K)
    for grasp in (0, 1):
        scene.gripper = grasp
        scene.objects = {}
        actual = render_scene(np.zeros((480, 640, 3), np.uint8), scene, p.stereo.K)
        expected = np.zeros_like(actual)
        segments, closed = engine._get_segments_3d_oriented_binary(
            {
                "midpoint_pose_opt_world": scene.hand_in_cam.tolist(),
                "grasp_state": grasp,
            }
        )
        palette = [
            getattr(engine.cfg, f"color_hand_closed_{i}")
            if closed
            else getattr(engine.cfg, f"color_hand_{i}_line")
            for i in (1, 2, 3, 4)
        ]
        c1, c2, c3, c4 = palette
        for index, (a, b) in enumerate(segments):
            start, end = (c4, c3) if index < 2 else (c2, c1)
            points = np.linspace(a, b, 6)
            projected = points @ K.T
            for j, pt in enumerate(projected):
                uv = pt[:2] / pt[2]
                engine._draw_kpt_with_core(
                    expected, *uv, interpolate_bgr(start, end, j / 5), 4
                )
        np.testing.assert_array_equal(actual, expected)


def test_event_updates_skip_static_objects_and_relocate_after_release():
    p, objects, now = scene_perception()
    p.config.perception["object_update_mode"] = "events"
    requested = []

    def observe(obs, object_keys=("obj1", "obj2"), scene=None):
        requested.append(tuple(object_keys))
        return {key: obj for key, obj in objects.items() if key in object_keys}

    p.observe = observe
    p._locate = lambda pts, existing=None: deepcopy(pts)
    scene = p.initialize_scene(observation())
    fixed = scene.reference_anchor.T_in_cam.copy()
    now[0] = 10
    scene = p.update_scene(observation(), scene)
    assert requested[-1] == ()
    assert scene.last_seen == {"obj1": 0, "obj2": 0}
    now[0] = 11
    scene = p.update_scene(observation(gripper=1), scene)
    assert scene.latched_object == "obj2"
    del objects["obj2"]
    now[0] = 12
    scene = p.update_scene(observation(x=0.1, gripper=1), scene)
    assert requested[-1] == ()
    assert scene.objects["obj2"].T_in_cam[0, 3] == pytest.approx(0.1)
    now[0] = 13
    scene = p.update_scene(observation(x=0.2), scene)
    assert requested[-1] == ("obj2",)
    assert scene.relocalization_started == {"obj2": 13}
    now[0] = 13.5
    scene = p.update_scene(observation(x=0.2, gripper=1), scene)
    assert scene.latched_object is None  # Pending relocation cannot be grasped again.
    now[0] = 14.1
    with pytest.raises(ValueError, match="obj2.*expired"):
        p.update_scene(observation(), scene)
    objects["obj2"] = ObjectState(pose(0.25))
    scene = p.update_scene(observation(), scene)
    assert not scene.relocalization_started
    assert scene.objects["obj2"].T_in_cam[0, 3] == pytest.approx(0.25)
    now[0] = 30
    scene = p.update_scene(observation(), scene)
    assert requested[-1] == ()
    np.testing.assert_array_equal(fixed, scene.reference_anchor.T_in_cam)


def test_event_masks_use_current_projection_without_depth_or_object_detection():
    from unittest.mock import Mock

    p, objects, _ = scene_perception()
    scene = p.initialize_scene(observation())
    points = np.array([[-0.03, -0.03, 0], [0.03, -0.03, 0], [0.03, 0.03, 0]])
    scene.objects["obj2"].kpts_local = points
    before = p._object_box(scene.objects["obj2"])
    scene.objects["obj2"].T_in_cam[0, 3] += 0.1
    after = p._object_box(scene.objects["obj2"])
    np.testing.assert_allclose(after - before, [50, 0, 50, 0], atol=1e-4)
    p.segmentation = Mock()
    p.segmentation.segment.return_value = {
        k: np.zeros((480, 640), bool) for k in ("obj1", "obj2", "arms")
    }
    p.stereo.estimate = Mock(side_effect=AssertionError("No depth needed"))
    points = Perception.observe(p, observation(), (), scene)
    assert points == {}
    assert p.segmentation.segment.call_args.args[1] == {}
    assert set(p.segmentation.segment.call_args.kwargs["object_boxes"]) == {
        "obj1",
        "obj2",
    }
    p.stereo.estimate.assert_not_called()


def test_disabled_arm_erasure_keeps_event_localization_and_rendering():
    from itertools import product
    from unittest.mock import Mock, patch

    cfg = config()
    cfg.perception.update(erase_arms=False, object_update_mode="events")
    del cfg.perception["erase_prompt"]
    del cfg.perception["lama"]
    segmentation = Mock()
    with patch("lerobot_policy_humanego.perception.Inpainter") as inpainter:
        p = Perception(cfg, segmentation=segmentation)
    inpainter.assert_not_called()
    assert p.inpainter is None
    obs = observation()
    with pytest.raises(
        RuntimeError, match="Scene measurement must precede inpainting"
    ):
        p.erase_arms(obs.frame)

    masks = {key: np.ones((480, 640), bool) for key in ("obj1", "obj2")}
    segmentation.segment.return_value = masks
    corners = np.array(list(product((-0.03, 0.03), (-0.02, 0.02), (-0.01, 0.01))))
    invalid_depth = np.full((480, 640), np.nan, dtype=np.float32)
    depth = StereoDepthResult(invalid_depth, invalid_depth, np.isfinite(invalid_depth))
    p.stereo.estimate = Mock(return_value=depth)
    p.stereo.points_from_mask = Mock(
        side_effect=[
            corners + [-0.3, 0, 0.8],
            corners + [0, 0, 0.8],
            corners + [0.25, 0, 0.8],
        ]
    )
    scene = p.initialize_scene(obs)
    segmentation.segment.assert_called_once_with(
        obs.frame.left_rgb, cfg.perception["object_prompts"], None
    )
    p.stereo.estimate.assert_called_once_with(obs.frame)
    assert set(p.masks) == {"obj1", "obj2"}

    segmentation.segment.reset_mock()
    p.stereo.estimate.reset_mock()
    obs = observation(gripper=1)
    left_rgb = np.full_like(obs.frame.left_rgb, [17, 31, 79])
    obs = Observation(StereoFrame(left_rgb, obs.frame.right_rgb), obs.robot)
    scene = p.update_scene(obs, scene)
    assert scene.latched_object == "obj2"
    segmentation.segment.assert_not_called()
    p.stereo.estimate.assert_not_called()
    assert p.masks == {}
    assert p._last_depth is None
    clean = p.erase_arms(obs.frame)
    np.testing.assert_array_equal(clean, obs.frame.left_rgb[..., ::-1])
    assert p.diagnostics["inpainting"] == "disabled"
    assert p.diagnostics["arm_erasure_enabled"] is False

    rendering = {}
    canvas = render_scene(clean, scene, p.stereo.K, diagnostics=rendering)
    np.testing.assert_array_equal(canvas[0, 0], [79, 31, 17])
    assert np.any(canvas != [79, 31, 17])
    assert rendering["hand"]["points_drawn"] == 24
    assert rendering["obj1"]["points_drawn"] == 8
    assert rendering["obj2"]["points_drawn"] == 8

    obs = observation(x=0.2)
    segmentation.segment.return_value = {"obj2": masks["obj2"]}
    scene = p.update_scene(obs, scene)
    segmentation.segment.assert_called_once_with(
        obs.frame.left_rgb, {"obj2": cfg.perception["object_prompts"]["obj2"]}, None
    )
    p.stereo.estimate.assert_called_once_with(obs.frame)
    assert scene.latched_object is None
    assert not scene.relocalization_started
    assert scene.objects["obj2"].T_in_cam[0, 3] == pytest.approx(0.25)


@pytest.mark.parametrize("arm_mode", ["single_right", "single_left", "bimanual"])
def test_startup_probe_without_arm_erasure_warms_depth_and_object_segmentation(arm_mode):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import torch
    from lerobot_policy_humanego.processor_humanego import HumanEgoPerceptionStep

    cfg = config()
    cfg.deployment["arm_mode"] = arm_mode
    cfg.perception["erase_arms"] = False
    del cfg.perception["erase_prompt"]
    # The probe must not even read an inpainter attribute when disabled.
    segmentation = Mock()
    step = HumanEgoPerceptionStep(cfg)
    step.processor = SimpleNamespace(
        config=cfg, perception=SimpleNamespace(segmentation=segmentation, stereo=Mock())
    )
    state_size = 20 if arm_mode == "bimanual" else 10
    batch = {"observation.state": torch.zeros((1, state_size))}
    if arm_mode == "bimanual":
        batch["observation.arm_active"] = torch.zeros((1, 2))
    transition = {
        "observation": batch,
        "complementary_data": {"task": ["warmup"]},
    }

    result = step(transition)
    step.processor.perception.stereo.estimate.assert_called_once()
    assert result["observation"] == {"observation.humanego.startup_probe": True}
    segmentation.segment.assert_called_once()
    rgb, prompts, erase_prompt = segmentation.segment.call_args.args
    assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8 and not rgb.any()
    assert prompts == cfg.perception["object_prompts"]
    assert erase_prompt is None


@pytest.mark.parametrize(
    "x,z,expected",
    [(0, 0.8, "visible"), (10, 0.8, "outside_image"), (0, -0.2, "depth_clipped")],
)
def test_gripper_projection_reports_why_points_are_missing(x, z, expected):
    p, _, _ = scene_perception()
    scene = p.initialize_scene(observation())
    scene.objects = {}
    scene.hand_in_cam = pose(x=x, z=z)
    diagnostics = {}
    image = render_scene(
        np.zeros((480, 640, 3), np.uint8), scene, p.stereo.K, diagnostics=diagnostics
    )
    hand = diagnostics["hand"]
    assert hand["points_total"] == 24
    if expected == "visible":
        assert hand["points_drawn"] == 24
        assert image.any()
    else:
        assert hand["points_drawn"] == 0
        assert hand[expected] == 24
        assert not image.any()


def test_saved_canvas_keeps_pose_and_projection_diagnostics(tmp_path):
    import json
    from lerobot_policy_humanego.processor_humanego import HumanEgoProcessor

    p, _, _ = scene_perception()
    p.config.deployment["diagnostic_dir"] = str(tmp_path)
    p.masks = {key: np.zeros((480, 640), bool) for key in ("obj1", "obj2", "arms")}
    processor = HumanEgoProcessor(p.config, p)
    obs = observation()
    processor(obs)
    paths = list(tmp_path.glob("*_model_canvas.json"))
    assert len(paths) == 1
    assert paths[0].with_suffix(".png").exists()
    saved = json.loads(paths[0].read_text())
    np.testing.assert_allclose(saved["T_left_rect_from_EE"], obs.robot.T_ee_in_cam)
    assert saved["rendering"]["hand"]["points_drawn"] == 24
    assert saved["canvas_hw"] == [1232, 1624]


def test_canvas_disk_error_does_not_prevent_prepared_observation(tmp_path):
    from lerobot_policy_humanego.processor_humanego import HumanEgoProcessor

    p, _, _ = scene_perception()
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    p.config.deployment["diagnostic_dir"] = str(blocked)
    p.masks = {key: np.zeros((480, 640), bool) for key in ("obj1", "obj2", "arms")}
    prepared = HumanEgoProcessor(p.config, p)(observation())
    assert prepared.clean_bgr.shape == (1232, 1624, 3)


def _install_fake_hf_hub(monkeypatch, download=None, *, offline=False):
    import sys
    import types

    class FakeLocalEntryNotFoundError(FileNotFoundError):
        pass

    hf_mod = types.ModuleType("huggingface_hub")
    hf_mod.__path__ = []
    constants_mod = types.ModuleType("huggingface_hub.constants")
    constants_mod.HF_HUB_OFFLINE = offline
    errors_mod = types.ModuleType("huggingface_hub.errors")
    errors_mod.LocalEntryNotFoundError = FakeLocalEntryNotFoundError
    hf_mod.constants = constants_mod
    hf_mod.errors = errors_mod
    if download is not None:
        hf_mod.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hf_mod)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", constants_mod)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors_mod)
    return FakeLocalEntryNotFoundError


def test_resolve_hub_file_prefers_local_paths_and_cache(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from lerobot_policy_humanego.perception import _resolve_hub_file

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    download = Mock(return_value="/cached/model.pt")
    not_found = _install_fake_hf_hub(monkeypatch, download=download)

    direct_file = tmp_path / "weights.onnx"
    direct_file.write_bytes(b"ok")
    assert _resolve_hub_file("org/repo", str(direct_file), revision="rev") == str(
        direct_file
    )
    assert _resolve_hub_file(str(direct_file), "ignored.pt", revision="rev") == str(
        direct_file
    )
    assert _resolve_hub_file(str(tmp_path), "weights.onnx", revision="rev") == str(
        direct_file
    )
    with pytest.raises(FileNotFoundError):
        _resolve_hub_file(str(tmp_path / "missing.pt"), "weights.onnx")
    download.assert_not_called()

    assert _resolve_hub_file("org/repo", "file.pt", revision="rev1") == "/cached/model.pt"
    download.assert_called_once_with(
        "org/repo", "file.pt", revision="rev1", local_files_only=True
    )

    download.reset_mock()
    download.side_effect = [not_found("missing"), "/downloaded/model.pt"]
    assert (
        _resolve_hub_file("org/repo", "file.pt", revision="rev1")
        == "/downloaded/model.pt"
    )
    assert download.call_args_list[0].kwargs == {
        "revision": "rev1",
        "local_files_only": True,
    }
    assert download.call_args_list[1].kwargs == {"revision": "rev1"}

    download.reset_mock()
    download.side_effect = not_found("missing")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(not_found):
        _resolve_hub_file("org/repo", "file.pt", revision="rev1")
    download.assert_called_once_with(
        "org/repo", "file.pt", revision="rev1", local_files_only=True
    )


def test_load_pretrained_local_first_prefers_local_dir_and_cache(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from lerobot_policy_humanego.perception import _load_pretrained_local_first

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    _install_fake_hf_hub(monkeypatch)
    loader = Mock()
    loader.from_pretrained.return_value = "loaded"

    local_dir = tmp_path / "dino"
    local_dir.mkdir()
    assert (
        _load_pretrained_local_first(
            loader, str(local_dir), revision="rev1", backend="pil"
        )
        == "loaded"
    )
    loader.from_pretrained.assert_called_once_with(
        str(local_dir), local_files_only=True, backend="pil"
    )

    loader.from_pretrained.reset_mock()
    assert (
        _load_pretrained_local_first(
            loader, "IDEA-Research/grounding-dino-tiny", revision="rev1", backend="pil"
        )
        == "loaded"
    )
    loader.from_pretrained.assert_called_once_with(
        "IDEA-Research/grounding-dino-tiny",
        revision="rev1",
        local_files_only=True,
        backend="pil",
    )

    loader.from_pretrained.reset_mock()
    loader.from_pretrained.side_effect = [OSError("cache miss"), "downloaded"]
    assert (
        _load_pretrained_local_first(
            loader, "IDEA-Research/grounding-dino-tiny", revision="rev1", backend="pil"
        )
        == "downloaded"
    )
    assert loader.from_pretrained.call_args_list[0].kwargs == {
        "revision": "rev1",
        "local_files_only": True,
        "backend": "pil",
    }
    assert loader.from_pretrained.call_args_list[1].kwargs == {
        "revision": "rev1",
        "backend": "pil",
    }

    loader.from_pretrained.reset_mock()
    loader.from_pretrained.side_effect = OSError("cache miss")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(OSError, match="cache miss"):
        _load_pretrained_local_first(
            loader, "IDEA-Research/grounding-dino-tiny", revision="rev1"
        )
    loader.from_pretrained.assert_called_once_with(
        "IDEA-Research/grounding-dino-tiny", revision="rev1", local_files_only=True
    )


def test_load_kernel_local_first_prefers_cached_kernel(tmp_path, monkeypatch):
    import sys
    import types
    from unittest.mock import Mock
    from lerobot_policy_humanego.perception import _load_kernel_local_first

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    not_found = _install_fake_hf_hub(monkeypatch)
    kernels_mod = types.ModuleType("kernels")
    kernels_mod.install_kernel = Mock(return_value=("deformable_detr", tmp_path))
    kernels_mod.get_local_kernel = Mock(return_value="local_kernel")
    kernels_mod.get_kernel = Mock(return_value="remote_kernel")
    monkeypatch.setitem(sys.modules, "kernels", kernels_mod)

    assert (
        _load_kernel_local_first("kernels-community/deformable-detr", revision="abc")
        == "local_kernel"
    )
    kernels_mod.install_kernel.assert_called_once_with(
        "kernels-community/deformable-detr", revision="abc", local_files_only=True
    )
    kernels_mod.get_local_kernel.assert_called_once_with(tmp_path, "deformable_detr")
    kernels_mod.get_kernel.assert_not_called()

    kernels_mod.install_kernel.reset_mock()
    kernels_mod.get_local_kernel.reset_mock()
    kernels_mod.install_kernel.side_effect = not_found("missing")
    assert (
        _load_kernel_local_first("kernels-community/deformable-detr", revision="abc")
        == "remote_kernel"
    )
    kernels_mod.get_kernel.assert_called_once_with(
        "kernels-community/deformable-detr", revision="abc"
    )

    kernels_mod.install_kernel.reset_mock()
    kernels_mod.get_kernel.reset_mock()
    kernels_mod.install_kernel.side_effect = FileNotFoundError("variant missing")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(FileNotFoundError):
        _load_kernel_local_first("kernels-community/deformable-detr", revision="abc")
    kernels_mod.get_kernel.assert_not_called()


def test_inference_pose_method_config_validation_and_task_override(tmp_path):
    cfg = load_config(ROOT / "cfg/inference/params.yaml")
    assert cfg.perception["pose_method"] == "support_plane_dense"
    assert cfg.perception["pose_estimation"]["inplane_heading_mode"] == "obb"
    assert cfg.perception["pose_estimation"]["use_volumetric_center"] is False

    import yaml

    params = yaml.safe_load((ROOT / "cfg/inference/params.yaml").read_text(encoding="utf-8"))
    params["perception"]["pose_method"] = {"obj1": "pca1", "default": "support_plane_dense"}
    params["perception"]["pose_estimation"]["inplane_heading_mode"] = "pca"
    params["camera"]["intrinsics_path"] = str((ROOT / "cfg/inference/intrinsics.yaml").resolve())
    params["camera"]["extrinsics_path"] = str((ROOT / "cfg/inference/extrinsics.yaml").resolve())
    params["perception"]["stereo"]["config_path"] = cfg.perception["stereo"]["config_path"]
    params["tasks_dir"] = str((ROOT / "cfg/inference/tasks").resolve())
    custom = tmp_path / "params.yaml"
    custom.write_text(yaml.safe_dump(params), encoding="utf-8")
    loaded = load_config(custom)
    assert loaded.perception["pose_method"] == {
        "obj1": "pca1",
        "default": "support_plane_dense",
    }
    assert loaded.perception["pose_estimation"]["inplane_heading_mode"] == "pca"

    params["perception"]["pose_method"] = "nonexistent_method"
    custom.write_text(yaml.safe_dump(params), encoding="utf-8")
    with pytest.raises(ValueError, match="perception.pose_method"):
        load_config(custom)


def test_inference_support_plane_dense_obb_matches_stereo_lifter_and_supports_custom():
    from unittest.mock import Mock
    from preprocess_stereo.StereoObjectLifter import StereoObjectLifterEngine
    from utils.pose_estimators import register_pose_method, unregister_pose_method

    cfg = config()
    cfg.perception["pose_method"] = "support_plane_dense"
    cfg.perception["pose_estimation"]["inplane_heading_mode"] = "obb"
    p = Perception(cfg, segmentation=Mock(), inpainter=object())
    depth, mask, surface_points, normal, _ = tilted_cube_depth(p.stereo, 0.034)
    p._last_depth = depth
    p.masks = {"obj1": mask, "obj2": np.zeros_like(mask)}

    # Place a context object next to obj1 on the same tilted tabletop.
    obj2_pts = surface_points + np.array([0.12, 0.0, 0.0])
    located = p._locate({"obj1": surface_points, "obj2": obj2_pts})
    assert set(located) == {"obj1", "obj2"}
    assert p.diagnostics["pose_methods"] == {
        "obj1": "support_plane_dense",
        "obj2": "support_plane_dense",
    }

    dense1 = p.stereo.dense_points_from_mask(depth, mask)
    lifter_T1, _ = StereoObjectLifterEngine.estimate_object_pose(
        surface_points,
        True,
        None,
        "support_plane_dense",
        None,
        support_normal=normal,
        cfg=cfg.perception["pose_estimation"],
        dense_points_cam=dense1,
    )
    lifter_T2, _ = StereoObjectLifterEngine.estimate_object_pose(
        obj2_pts,
        False,
        lifter_T1[:3, 3],
        "support_plane_dense",
        None,
        support_normal=None,
        cfg=cfg.perception["pose_estimation"],
        dense_points_cam=None,
    )
    np.testing.assert_allclose(located["obj1"].T_in_cam, lifter_T1, atol=1e-5)
    np.testing.assert_allclose(located["obj2"].T_in_cam, lifter_T2, atol=1e-5)

    # Pluggable custom estimator works identically in Perception._locate.
    def custom_identity(inp):
        T = np.eye(4)
        T[:3, 3] = inp.points_cam.mean(axis=0)
        return T, {"method": "custom_test"}

    register_pose_method("custom_infer_test", custom_identity)
    try:
        cfg.perception["pose_method"] = "custom_infer_test"
        custom_out = p._locate({"obj1": surface_points})
        np.testing.assert_allclose(custom_out["obj1"].T_in_cam[:3, :3], np.eye(3), atol=1e-6)
        assert p.diagnostics["pose_methods"]["obj1"] == "custom_infer_test"
    finally:
        unregister_pose_method("custom_infer_test")


def test_render_scene_uses_distinct_training_palette_for_multi_object_scenes():
    from lerobot_policy_humanego.data_types import SceneState
    from lerobot_policy_humanego.rendering import OBJECT_COLOR_PALETTE, TRAINING_RENDERING

    K = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    offsets = {"obj1": -0.24, "obj2": -0.08, "obj3": 0.08, "obj4": 0.24}
    objects = {
        key: ObjectState(pose(x=x, y=0.0, z=0.8), np.zeros((1, 3), dtype=np.float32))
        for key, x in offsets.items()
    }
    scene = SceneState(
        objects=objects,
        reference_anchor=deepcopy(objects["obj1"]),
        hand_in_cam=pose(x=0.0, y=-0.35, z=0.8),
        gripper=0.0,
        last_seen=dict.fromkeys(objects, 0.0),
        model_anchor_key="obj1",
    )
    # Even if a caller only provides obj1/obj2 in settings, obj3/obj4 must use
    # the training VisualKpts palette instead of falling back to obj2 green.
    legacy_settings = deepcopy(TRAINING_RENDERING) | {
        "object_colors": {"obj1": [255, 255, 0], "obj2": [0, 255, 0]},
    }
    diagnostics = {}
    canvas = render_scene(
        np.zeros((480, 640, 3), np.uint8),
        scene,
        K,
        settings=legacy_settings,
        diagnostics=diagnostics,
    )
    for key, expected_bgr in zip(("obj1", "obj2", "obj3", "obj4"), OBJECT_COLOR_PALETTE, strict=True):
        u, v = map(int, diagnostics[key]["uv_min_px"])
        # Sample the outer ring of the drawn keypoint (radius=5, white core=1).
        np.testing.assert_array_equal(canvas[v, u + 3], expected_bgr)


def test_kinematic_mode_freezes_released_object_without_relocalization():
    p, objects, now = scene_perception()
    p.config.perception["object_update_mode"] = "kinematic"
    requested = []

    def observe(obs, object_keys=("obj1", "obj2"), scene=None):
        requested.append(tuple(object_keys))
        return {key: obj for key, obj in objects.items() if key in object_keys}

    p.observe = observe
    p._locate = lambda pts, existing=None: deepcopy(pts)
    scene = p.initialize_scene(observation())
    assert requested == [("obj1", "obj2")]

    # Grasp obj2 at x=0 and carry it to x=0.1.
    now[0] = 11
    scene = p.update_scene(observation(gripper=1), scene)
    assert scene.latched_object == "obj2"
    now[0] = 12
    scene = p.update_scene(observation(x=0.1, gripper=1), scene)
    assert requested[-1] == ()
    assert scene.objects["obj2"].T_in_cam[0, 3] == pytest.approx(0.1)

    # Release at x=0.2: obj2 freezes at release pose with no visual relocalization.
    del objects["obj2"]
    now[0] = 13
    scene = p.update_scene(observation(x=0.2, gripper=0), scene)
    assert requested[-1] == ()
    assert scene.latched_object is None
    assert scene.relocalization_started == {}
    released_T = scene.objects["obj2"].T_in_cam.copy()
    assert released_T[0, 3] == pytest.approx(0.2)

    # Even long after object_ttl_s, no expiry occurs and obj2 stays frozen at release pose.
    now[0] = 50
    scene = p.update_scene(observation(x=0.5, gripper=0), scene)
    assert requested[-1] == ()
    assert scene.latched_object is None
    assert scene.relocalization_started == {}
    np.testing.assert_allclose(scene.objects["obj2"].T_in_cam, released_T)
