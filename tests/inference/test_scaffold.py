"""CPU-only checks for configuration readiness, input boundaries and imports."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import cv2
import yaml

from lerobot_policy_humanego.config import load_config, validate_runtime_config
from lerobot_policy_humanego.data_types import (
    ObjectState,
    Observation,
    RobotState,
    SceneState,
    StereoFrame,
)
from lerobot_policy_humanego.perception import Perception
from lerobot_policy_humanego.processor_humanego import (
    HumanEgoProcessor,
    validate_observation,
)


ROOT = Path(__file__).resolve().parents[2]
PARAMS = ROOT / "cfg" / "inference" / "params.yaml"
TASKS = ROOT / "cfg" / "inference" / "tasks"


class ScaffoldTests(unittest.TestCase):
    def test_paths_resolve_from_params_outside_repository_cwd(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                config = load_config(PARAMS)
            finally:
                os.chdir(previous)
        self.assertEqual(config.task, "pick_cube")
        self.assertEqual(config.task_source, TASKS / "pick_cube.yaml")
        self.assertEqual(
            Path(config.policy["ckpt"]),
            ROOT / "runs/pick_cube/HumanEgo_anchor/latest.pt",
        )
        self.assertEqual(config.perception["anchor_key"], "obj1")
        self.assertEqual(
            config.perception["object_prompts"],
            {"obj1": "a blue plastic container .", "obj2": "a red block ."},
        )
        self.assertEqual(
            Path(config.camera["intrinsics_path"]), PARAMS.parent / "intrinsics.yaml"
        )
        self.assertEqual(
            Path(config.camera["extrinsics_path"]), PARAMS.parent / "extrinsics.yaml"
        )
        self.assertEqual(config.policy["num_inference_steps"], 20)

    def test_task_override_selects_serve_bread(self):
        config = load_config(PARAMS, task="serve_bread")
        self.assertEqual(config.task, "serve_bread")
        self.assertEqual(config.task_source, TASKS / "serve_bread.yaml")
        self.assertEqual(
            Path(config.policy["ckpt"]), ROOT / "runs/serve_bread/humanego_off/latest.pt"
        )
        self.assertEqual(config.perception["anchor_key"], "obj2")
        self.assertEqual(
            config.perception["object_prompts"],
            {"obj1": "piece of bread .", "obj2": "a blue plate ."},
        )
        self.assertEqual(config.deployment["name"], "humanego-pick-cube-anchor")

    def test_task_settings_merge_and_resolve_noise_from_task(self):
        with tempfile.TemporaryDirectory() as directory:
            base = self.make_complete_config(directory)
            params = yaml.safe_load(base.source.read_text())
            params["deployment"]["grasp_assist"]["arms"]["right"] = {
                "estimate_volume_center": False,
            }
            base.source.write_text(yaml.safe_dump(params))
            task = yaml.safe_load(base.task_source.read_text())
            task.update(
                name="pick_cube",
                description="Pick the cube.",
                object_colors={"obj2": [1, 2, 3]},
                grasp_assist={
                    "enabled": True,
                    "target_object_key": "obj2",
                    "trigger_distance_m": 0.2,
                    "arms": {
                        "right": {"max_correction_m": 0.04},
                        "left": {"position_gain": 0.5},
                    },
                },
                noise_seed=42,
                noise_path="noise.npy",
            )
            base.task_source.write_text(yaml.safe_dump(task))
            config = load_config(base.source)
            self.assertEqual(config.policy["noise_seed"], 42)
            self.assertEqual(
                config.policy["noise_path"], str(base.task_source.parent / "noise.npy")
            )
            expected_rendering = base.perception["rendering"] | {
                "object_colors": {
                    "obj1": [255, 255, 0],
                    "obj2": [1, 2, 3],
                    "obj3": [255, 0, 255],
                    "obj4": [0, 0, 255],
                }
            }
            self.assertEqual(config.perception["rendering"], expected_rendering)
            self.assertEqual(
                config.deployment["grasp_assist"],
                base.deployment["grasp_assist"] | {
                    "enabled": True,
                    "target_object_key": "obj2",
                    "trigger_distance_m": 0.2,
                    "arms": {
                        "right": {
                            "estimate_volume_center": False,
                            "max_correction_m": 0.04,
                        },
                        "left": {"position_gain": 0.5},
                    },
                },
            )

    def test_params_reject_removed_placement_clearance(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_complete_config(directory)
            params = yaml.safe_load(config.source.read_text())
            params["deployment"]["placement_clearance"] = None
            config.source.write_text(yaml.safe_dump(params))
            with self.assertRaisesRegex(
                ValueError, r"deployment\.placement_clearance has been removed"
            ):
                load_config(config.source)

    def test_invalid_task_name_and_missing_task_file(self):
        for name in ("../escape", "a/b", "", 7):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "invalid task name"):
                    load_config(PARAMS, task=name)
        with self.assertRaisesRegex(
            FileNotFoundError, r"Task config not found: .*missing\.yaml"
        ):
            load_config(PARAMS, task="missing")

    def test_invalid_task_definition(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_complete_config(directory)
            path = config.task_source
            valid = yaml.safe_load(path.read_text())
            for values, message in (
                (
                    {"ckpt": valid["ckpt"]},
                    "missing required task keys: anchor_key, object_prompts",
                ),
                (valid | {"typo": 1}, "unknown task keys: typo"),
                (
                    valid | {"placement_clearance": {"enabled": False}},
                    "unknown task keys: placement_clearance",
                ),
                (
                    valid | {"name": "serve_bread"},
                    "task name 'serve_bread' must match 'pick_cube'",
                ),
                (valid | {"object_prompts": []}, "object_prompts must be a mapping"),
                (valid | {"object_colors": []}, "object_colors must be a mapping"),
                (valid | {"grasp_assist": []}, "grasp_assist must be a mapping"),
            ):
                with self.subTest(message=message):
                    path.write_text(yaml.safe_dump(values))
                    with self.assertRaisesRegex(ValueError, message):
                        load_config(config.source)

    def test_inline_params_remain_supported_and_task_overrides_them(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_complete_config(directory).source
            task_config = load_config(path)
            params = yaml.safe_load(path.read_text())
            params["policy"]["ckpt"] = "inline/latest.pt"
            params["perception"].update(
                anchor_key="custom", object_prompts={"custom": "a box ."}
            )
            path.write_text(yaml.safe_dump(params))
            config = load_config(path)
            self.assertEqual(config, task_config)

            del params["task"]
            path.write_text(yaml.safe_dump(params))
            config = load_config(path)
            self.assertIsNone(config.task)
            self.assertIsNone(config.task_source)
            self.assertEqual(config.policy["ckpt"], str(path.parent / "inline/latest.pt"))
            self.assertEqual(config.perception["anchor_key"], "custom")
            self.assertEqual(config.perception["object_prompts"], {"custom": "a box ."})

    def test_runner_snapshot_serializes_task_path_and_fingerprints_task_name(self):
        from lerobot_policy_humanego import server

        with tempfile.TemporaryDirectory() as directory:
            config = self.make_complete_config(directory)
            config.policy["device"] = "cpu"
            policy = Mock()
            policy.policy.ode_cache = True
            policy.policy.cuda_graph = False
            policy.fixed_noise.cpu.return_value.numpy.return_value = np.zeros(1)
            cfg = server.server_config(config)
            run_dir = Path(directory)
            with (
                patch.object(server, "HumanEgoPolicy", return_value=policy),
                patch.object(
                    server, "make_humanego_pre_post_processors", return_value=(None, None)
                ),
                patch.object(server, "PolicyRunner"),
            ):
                _, identity = server.load_runner(config, cfg, run_dir=run_dir)
                snapshot = json.loads((run_dir / "config.json").read_text())
                self.assertEqual(snapshot["task"], "pick_cube")
                self.assertEqual(snapshot["task_source"], str(config.task_source))
                self.assertEqual(snapshot["artifact_identity"], identity)
                inline = replace(config, task=None, task_source=None)
                _, inline_identity = server.load_runner(inline, cfg, run_dir=run_dir)
                self.assertNotEqual(identity, inline_identity)
                snapshot = json.loads((run_dir / "config.json").read_text())
                self.assertIsNone(snapshot["task_source"])

    def test_recording_fixture_embeds_selected_task(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "recording.json"
            camera = {"resolution": [640, 480], "k": np.eye(3).tolist()}
            right = np.eye(4)
            right[0, 3] = 0.06
            source.write_text(json.dumps({
                "source": "recording.mp4",
                "cameras": {
                    "left": camera | {"c2d": np.eye(4).tolist()},
                    "right": camera | {"c2d": right.tolist()},
                },
            }))
            script = Path(__file__).with_name("make_recording_fixture.py")
            capture = Mock()
            capture.read.return_value = (True, np.zeros((480, 1280, 3), np.uint8))
            with (
                patch.object(cv2, "VideoCapture", return_value=capture),
                patch.object(sys, "argv", [
                    str(script), "--source", str(source), "--params", str(PARAMS),
                    "--output", str(folder), "--task", "serve_bread",
                ]),
            ):
                runpy.run_path(str(script), run_name="__main__")
            selected = load_config(PARAMS, task="serve_bread")
            path = folder / "params.yaml"
            params = yaml.safe_load(path.read_text())
            self.assertNotIn("task", params)
            self.assertNotIn("tasks_dir", params)
            recording = load_config(path)
            self.assertEqual(recording.policy["ckpt"], selected.policy["ckpt"])
            self.assertEqual(recording.perception["anchor_key"], "obj2")
            self.assertEqual(
                recording.perception["object_prompts"],
                selected.perception["object_prompts"],
            )

    def test_erase_arms_defaults_to_true_and_requires_boolean(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_complete_config(directory).source
            params = yaml.safe_load(path.read_text())
            perception = params["perception"]
            del perception["erase_arms"]
            path.write_text(yaml.safe_dump(params))
            self.assertIs(load_config(path).perception["erase_arms"], True)

            del perception["erase_prompt"]
            del perception["lama"]
            perception["erase_arms"] = False
            path.write_text(yaml.safe_dump(params))
            self.assertIs(load_config(path).perception["erase_arms"], False)

            for invalid in (1, "false"):
                with self.subTest(erase_arms=invalid):
                    perception["erase_arms"] = invalid
                    path.write_text(yaml.safe_dump(params))
                    with self.assertRaisesRegex(
                        ValueError, r"^perception\.erase_arms must be a boolean$"
                    ):
                        load_config(path)

    def test_ode_config_defaults_and_valid_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_complete_config(directory).source
            params = yaml.safe_load(path.read_text())
            policy = params["policy"]
            for name in ("ode_cache", "cuda_graph"):
                policy.pop(name, None)
            path.write_text(yaml.safe_dump(params))
            loaded = load_config(path).policy
            self.assertIs(loaded["ode_cache"], True)
            self.assertIs(loaded["cuda_graph"], True)

            for cached, graph in ((False, False), (True, False), (True, True)):
                with self.subTest(ode_cache=cached, cuda_graph=graph):
                    policy.update(ode_cache=cached, cuda_graph=graph)
                    path.write_text(yaml.safe_dump(params))
                    loaded = load_config(path).policy
                    self.assertIs(loaded["ode_cache"], cached)
                    self.assertIs(loaded["cuda_graph"], graph)

    def test_ode_config_rejects_invalid_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_complete_config(directory).source
            params = yaml.safe_load(path.read_text())
            policy = params["policy"]
            for name in ("ode_cache", "cuda_graph"):
                for invalid in (1, "false", None):
                    with self.subTest(name=name, value=invalid):
                        policy.update(ode_cache=True, cuda_graph=True)
                        policy[name] = invalid
                        path.write_text(yaml.safe_dump(params))
                        with self.assertRaisesRegex(
                            ValueError, rf"^policy\.{name} must be a boolean$"
                        ):
                            load_config(path)

            policy.update(ode_cache=False, cuda_graph=True)
            path.write_text(yaml.safe_dump(params))
            with self.assertRaisesRegex(
                ValueError, r"^policy\.cuda_graph requires policy\.ode_cache$"
            ):
                load_config(path)

    def test_templates_report_missing_calibration(self):
        config = load_config(PARAMS)
        raw = yaml.safe_load(
            (PARAMS.parent / "stereo_raw_calibration.yaml").read_text()
        )
        self.assertAlmostEqual(
            config.extrinsics["T_left_from_right"][0][3],
            np.linalg.norm(raw["translation_left_to_right_m"]),
            places=12,
        )
        self.assertEqual(
            config.extrinsics["T_left_from_right"],
            [
                [1.0, 0.0, 0.0, 0.060039595259997],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        )
        _, _, p1, p2, *_ = cv2.stereoRectify(
            np.asarray(raw["left"]["K"], dtype=np.float64),
            np.asarray(raw["left"]["distortion"], dtype=np.float64),
            np.asarray(raw["right"]["K"], dtype=np.float64),
            np.asarray(raw["right"]["distortion"], dtype=np.float64),
            (640, 480),
            np.asarray(raw["rotation_left_to_right"], dtype=np.float64),
            np.asarray(raw["translation_left_to_right_m"], dtype=np.float64),
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )
        np.testing.assert_allclose(config.intrinsics["left"]["K"], p1[:, :3])
        np.testing.assert_allclose(config.intrinsics["right"]["K"], p2[:, :3])
        self.assertAlmostEqual(
            -p2[0, 3] / p2[0, 0], config.extrinsics["T_left_from_right"][0][3]
        )
        np.testing.assert_array_equal(config.extrinsics["T_EE_from_hand"], np.eye(4))
        config.extrinsics["T_EE_from_hand"] = None
        with self.assertRaises(ValueError) as error:
            validate_runtime_config(config)
        self.assertIn("extrinsics.T_EE_from_hand", str(error.exception))
        self.assertNotIn("intrinsics.left.K", str(error.exception))
        self.assertNotIn("intrinsics.right.K", str(error.exception))
        self.assertNotIn("extrinsics.T_left_from_right", str(error.exception))

    def make_complete_config(self, directory):
        directory = Path(directory)
        for source in PARAMS.parent.glob("*.yaml"):
            shutil.copyfile(source, directory / source.name)
        tasks_dir = directory / "tasks"
        shutil.copytree(TASKS, tasks_dir)
        params_path = directory / "params.yaml"
        params = yaml.safe_load(params_path.read_text())
        stereo = params["perception"]["stereo"]
        stereo["config_path"] = str((PARAMS.parent / stereo["config_path"]).resolve())
        stereo["ckpt_path"] = "model/stereo.pth"
        stereo["repo_path"] = "model"
        params["tasks_dir"] = "tasks"
        params["deployment"]["diagnostic_dir"] = "diagnostics"
        params_path.write_text(yaml.safe_dump(params))
        task_path = tasks_dir / "pick_cube.yaml"
        task = yaml.safe_load(task_path.read_text())
        task["ckpt"] = "../model/latest.pt"
        task_path.write_text(yaml.safe_dump(task))
        model = directory / "model"
        model.mkdir()
        # Only exercise file readiness; these are not loadable model artifacts.
        (model / "core").mkdir()
        for name in ("latest.pt", "config.json", "dataset_stats.json", "stereo.pth", "cfg.yaml",
                     "core/foundation_stereo.py"):
            (model / name).touch()
        config = load_config(params_path)
        K = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
        config.intrinsics["left"]["K"] = K
        config.intrinsics["right"]["K"] = K
        baseline = np.eye(4)
        baseline[0, 3] = 0.06
        config.extrinsics["T_left_from_right"] = baseline.tolist()
        config.extrinsics["T_EE_from_hand"] = np.eye(4).tolist()
        return config

    def test_stereo_requires_weights_and_rejects_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_complete_config(directory)
            (Path(directory) / "model/stereo.pth").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "stereo.pth"):
                validate_runtime_config(config)
            params = yaml.safe_load(config.source.read_text())
            stereo = params["perception"]["stereo"]
            settings = yaml.safe_load(Path(stereo["config_path"]).read_text())
            settings["fallback_to_sgbm"] = True
            stereo["config_path"] = "depth.yaml"
            (Path(directory) / "depth.yaml").write_text(yaml.safe_dump(settings))
            config.source.write_text(yaml.safe_dump(params))
            with self.assertRaisesRegex(ValueError, "fallback_to_sgbm"):
                load_config(config.source)

    def test_ready_config_requires_checkpoint_sidecars(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_complete_config(directory)
            validate_runtime_config(config)
            self.assertEqual(
                Path(config.deployment["diagnostic_dir"]),
                Path(directory) / "diagnostics",
            )
            (Path(directory) / "model/dataset_stats.json").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "dataset_stats.json"):
                validate_runtime_config(config)

    def test_runtime_resolves_log_directory_and_explicit_noise_path(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_complete_config(directory)
            params = yaml.safe_load(config.source.read_text())
            params["deployment"]["log_dir"] = "logs"
            params["policy"]["noise_path"] = "model/noise.npy"
            config.source.write_text(yaml.safe_dump(params))
            config = load_config(config.source)
            self.assertEqual(config.deployment["log_dir"], str(Path(directory) / "logs"))
            self.assertEqual(
                config.policy["noise_path"], str(Path(directory) / "model/noise.npy")
            )
            with self.assertRaisesRegex(FileNotFoundError, "noise.npy"):
                validate_runtime_config(config)

    def test_runtime_checks_metric_units_and_stereo_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_complete_config(directory)
            config.extrinsics["translation_unit"] = "mm"
            with self.assertRaisesRegex(ValueError, "translation_unit"):
                validate_runtime_config(config)
            config.extrinsics["translation_unit"] = "m"
            config.extrinsics["T_left_from_right"] = np.eye(4).tolist()
            with self.assertRaisesRegex(ValueError, "baseline"):
                validate_runtime_config(config)

    def test_runtime_rejects_nonrigid_tool_transform(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_complete_config(directory)
            config.extrinsics["T_EE_from_hand"][0][0] = 2.0
            with self.assertRaisesRegex(ValueError, "T_EE_from_hand.*rigid"):
                validate_runtime_config(config)

    def test_calibration_must_match_transmitted_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_complete_config(directory)
            path = Path(config.camera["intrinsics_path"])
            values = yaml.safe_load(path.read_text())
            values["image_size_hw"] = [1200, 1600]
            path.write_text(yaml.safe_dump(values))
            with self.assertRaisesRegex(ValueError, "transmitted image size"):
                load_config(config.source)

    def test_malformed_calibration_names_the_invalid_field(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_complete_config(directory)
            config.intrinsics["left"]["K"] = [["unknown"]]
            with self.assertRaisesRegex(ValueError, "intrinsics.left.K.*numeric"):
                validate_runtime_config(config)
            path = Path(config.camera["intrinsics_path"])
            values = yaml.safe_load(path.read_text())
            values["left"] = None
            path.write_text(yaml.safe_dump(values))
            with self.assertRaisesRegex(ValueError, "intrinsics.left.*mapping"):
                load_config(config.source)

    def test_lightweight_imports_do_not_import_model_or_hardware_runtimes(self):
        code = """
import importlib, sys
sys.path.insert(0, sys.argv[1])
for name in ('config', 'data_types', 'stereo', 'perception', 'rendering'):
    importlib.import_module('inference.' + name)
for name in ('torch', 'transformers', 'onnxruntime', 'pyrealsense2', 'lerobot'):
    assert name not in sys.modules, name
"""
        result = subprocess.run(
            [sys.executable, "-I", "-c", code, str(ROOT)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_object_state_preserves_positional_constructor_and_independent_defaults(
        self,
    ):
        first, second = ObjectState(np.eye(4)), ObjectState(np.eye(4))
        self.assertEqual(first.kpts_local.shape, (0, 3))
        self.assertEqual(first.kpts_local.dtype, np.float32)
        self.assertIsNot(first.kpts_local, second.kpts_local)
        points = np.ones((3, 3))
        self.assertIs(ObjectState(np.eye(4), points).kpts_local, points)

    def test_input_validation_and_reset_preserve_perception_owner(self):
        config = load_config(PARAMS)

        perception = Mock(spec=Perception)
        processor = HumanEgoProcessor(config, perception)
        image = np.zeros((480, 640, 3), np.uint8)
        observation = Observation(StereoFrame(image, image), RobotState(np.eye(4), 0.0))
        validate_observation(observation)
        processor.scene = SceneState({}, ObjectState(np.eye(4)), np.eye(4), 0.0)
        processor.reset()
        self.assertIsNone(processor.scene)
        self.assertIs(processor.perception, perception)
        bad = Observation(StereoFrame(image[:240], image), observation.robot)
        with self.assertRaisesRegex(ValueError, "left image"):
            validate_observation(bad)
        with self.assertRaisesRegex(ValueError, "gripper"):
            validate_observation(
                Observation(observation.frame, RobotState(np.eye(4), 2.0))
            )


if __name__ == "__main__":
    unittest.main()
