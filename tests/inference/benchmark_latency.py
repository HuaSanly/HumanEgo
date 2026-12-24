"""Synchronized stage timings and precision comparison using one real deployment."""

import argparse
from copy import deepcopy
from functools import wraps
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import time
from unittest.mock import patch

import cv2
import numpy as np
import torch
from lerobot.inference import ExecutionMode, ObservationSnapshot
from lerobot_policy_humanego import processor_humanego
from lerobot_policy_humanego.config import load_config
from lerobot_policy_humanego.modeling_humanego import _canonical_prefix_poses
from lerobot_policy_humanego.perception import Inpainter
from lerobot_policy_humanego.server import load_runner, server_config
from scipy.spatial.transform import Rotation


def summary(values):
    return {
        "mean_ms": float(np.mean(values) * 1000),
        "p95_ms": float(np.percentile(values, 95) * 1000),
    }


def mask_iou(masks, reference):
    return {
        key: float(
            np.logical_and(mask, reference[key]).sum()
            / max(1, np.logical_or(mask, reference[key]).sum())
        )
        for key, mask in masks.items()
        if key in reference
    }


def seam_metrics(actions, continuation, delay):
    target = _canonical_prefix_poses(continuation[delay].reshape(-1, 10))
    actual = _canonical_prefix_poses(actions[delay].reshape(-1, 10))
    relative = target[:, :3, :3].transpose(0, 2, 1) @ actual[:, :3, :3]
    return {
        "seam_pos_err_mm": float(np.linalg.norm(actual[:, :3, 3] - target[:, :3, 3], axis=1).max() * 1000),
        "seam_rot_err_deg": float(np.degrees(Rotation.from_matrix(relative).magnitude()).max()),
        "grasp_diff_max": float(np.abs(actions[:len(continuation), 9::10] - continuation[:, 9::10]).max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", type=Path, required=True)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--object-update-mode", choices=["continuous", "events", "kinematic"], default="continuous"
    )
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--compare-rtc", action="store_true")
    parser.add_argument("--rtc-delay", type=int, default=4)
    parser.add_argument("--rtc-horizon", type=int, default=15)
    parser.add_argument(
        "--settings", type=Path, help="JSON list of perception and ODE overrides"
    )
    parser.add_argument(
        "--diagnostics", choices=["off", "canvas", "full"], default="off"
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["float32/float32", "float16/float16", "bfloat16/bfloat16"],
    )
    args = parser.parse_args()
    config = load_config(args.config_path, task=args.task)
    if args.compare_rtc:
        if not 1 <= args.rtc_horizon < 50 or not 0 <= args.rtc_delay <= args.rtc_horizon or 2 * args.rtc_delay >= 50:
            parser.error("RTC comparison requires horizon in [1, 50), delay <= horizon, and 2 * delay < 50")
        config.deployment["rtc"].update(
            enabled=True, mode="guided", execution_horizon=args.rtc_horizon,
        )
    start = time.perf_counter()
    runner, _ = load_runner(config, server_config(config))
    torch.cuda.synchronize()
    report = {
        "initialization_s": time.perf_counter() - start,
        "gpu": torch.cuda.get_device_name(),
        "variants": {},
    }
    processor = next(
        s.processor for s in runner.preprocessor.steps if hasattr(s, "processor")
    )
    processor.config.perception["object_update_mode"] = args.object_update_mode
    if args.diagnostics == "off":
        processor.config.deployment["diagnostic_dir"] = None
    else:
        processor.config.deployment["diagnostic_dir"] = str(
            (args.output / "diagnostics").resolve()
        )
        processor.config.deployment["diagnostic_mode"] = args.diagnostics
    report["object_update_mode"] = args.object_update_mode
    perception = processor.perception
    engine = perception.segmentation
    policy = runner.policy.policy

    if args.observation.is_dir():
        data = {
            eye: cv2.cvtColor(
                cv2.imread(str(args.observation / f"{eye}_rgb.png")), cv2.COLOR_BGR2RGB
            )
            for eye in ("left", "right")
        }
        data["state"] = np.load(args.observation / "state.npy")
    else:
        data = np.load(args.observation)
    features = {
        "observation.images.head_left": data["left"],
        "observation.images.head_right": data["right"],
        "observation.state": data["state"],
    }
    stages = defaultdict(float)
    captured = {}

    def timed(fn, name):
        @wraps(fn)
        def call(*a, **kw):
            torch.cuda.synchronize()
            start = time.perf_counter()
            value = fn(*a, **kw)
            torch.cuda.synchronize()
            stages[name] += time.perf_counter() - start
            if name == "render":
                captured.update(
                    clean=a[0], canvas=value[0], is_flip=kw.get("is_flip", False)
                )
            elif name == "policy_ode":
                captured["done_prob"] = float(value[1])
            return value

        return call

    targets = [
        (engine.sam, "set_image", "sam_encode"),
        (engine.model, "forward", "dino"),
        (engine.sam, "predict", "sam_masks"),
        (perception.stereo, "estimate", "stereo"),
        (perception.stereo, "points_from_mask", "keypoints"),
        (Inpainter, "inpaint", "lama"),
        (processor_humanego, "render_side_scene", "render"),
        (policy, "prepare_image", "policy_image"),
        (policy, "build_ict", "ict"),
        (policy, "compute_anchor_uv", "anchor_uv"),
        (policy, "infer", "policy_ode"),
        (policy, "decode_ee_in_cam", "action_decode"),
    ]
    reference = None
    settings = json.loads(args.settings.read_text()) if args.settings else [{}]
    variants = [(v, s) for s in settings for v in args.variants]
    original_lama = deepcopy(processor.config.perception.get("lama", {}))
    original_erase_arms = processor.config.perception.get("erase_arms", True)
    original_ode_flags = {"ode_cache": policy.ode_cache, "cuda_graph": policy.cuda_graph}
    original_dino_kernel_revision = processor.config.perception["segmentation"].get(
        "dino_cuda_kernel_revision"
    )
    image_processor = engine.processor.image_processor
    original_shortest_edge = image_processor.size["shortest_edge"]
    original_joint_detection = engine.joint_object_detection
    zeros = np.zeros((480, 640, 3), np.uint8)
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for obj, attr, name in targets:
            stack.enter_context(
                patch.object(obj, attr, timed(getattr(obj, attr), name))
            )
        # __call__ is looked up on the class, so wrap the instance at its owner instead.
        stack.enter_context(
            patch.object(
                engine, "processor", timed(engine.processor, "dino_preprocess")
            )
        )
        names = set()
        for variant_index, (precision, settings) in enumerate(variants):
            variant = precision
            if args.settings:
                variant = settings.get(
                    "name", f"setting_{variant_index // len(args.variants)}"
                )
                if len(args.variants) > 1:
                    variant += "_" + precision.replace("/", "_")
            if variant in names:
                raise ValueError(f"Duplicate benchmark variant name: {variant}")
            names.add(variant)
            setup_start = time.perf_counter()
            engine.dino_precision, engine.sam_precision = precision.split("/")
            ode_flags = {name: settings.get(name, default)
                         for name, default in original_ode_flags.items()}
            for name, enabled in ode_flags.items():
                if type(enabled) is not bool:
                    raise ValueError(f"policy.{name} must be a boolean")
            if ode_flags["cuda_graph"] and not ode_flags["ode_cache"]:
                raise ValueError("policy.cuda_graph requires policy.ode_cache")
            policy.ode_cache = ode_flags["ode_cache"]
            policy.cuda_graph = ode_flags["cuda_graph"]
            policy._ode_graph_state = None
            erase_arms = settings.get("erase_arms", original_erase_arms)
            if type(erase_arms) is not bool:
                raise ValueError("perception.erase_arms must be a boolean")
            processor.config.perception["erase_arms"] = erase_arms
            if (
                perception.inpainter is not None
                and perception.inpainter.executor is not None
            ):
                perception.inpainter.executor.shutdown()
            perception.inpainter = None
            if erase_arms:
                processor.config.perception["lama"] = original_lama | settings.get(
                    "lama", {}
                )
                perception.inpainter = Inpainter(processor.config)
                # A new CUDA session needs its own warmup/capture.
                perception.inpainter.inpaint(
                    zeros, np.ones((480, 640), bool), np.zeros((480, 640), bool)
                )
            if args.settings:
                image_processor.size["shortest_edge"] = settings.get(
                    "dino_shortest_edge", original_shortest_edge
                )
                engine.joint_object_detection = settings.get(
                    "joint_object_detection", original_joint_detection
                )
                engine.set_dino_kernel(
                    settings.get(
                        "dino_cuda_kernel_revision",
                        original_dino_kernel_revision,
                    )
                )
            engine.segment(
                zeros,
                processor.config.perception["object_prompts"],
                processor.config.perception["erase_prompt"] if erase_arms else None,
            )
            torch.cuda.synchronize()
            setup_s = time.perf_counter() - setup_start
            samples = defaultdict(list)
            runner.reset(full=True)
            try:
                for index in range(args.requests + 2):
                    stages.clear()
                    captured.clear()
                    snapshot = ObservationSnapshot(
                        features, time.monotonic(), "pick_cube"
                    )
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    result = runner.predict(snapshot, mode=ExecutionMode.CHUNK)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    if index == 0:
                        initialization_ms = elapsed * 1000
                        valid_points = deepcopy(perception.diagnostics["valid_points"])
                        initial_masks = {
                            k: v.copy() for k, v in perception.masks.items()
                        }
                        initial_poses = {
                            k: v.T_in_cam.copy()
                            for k, v in processor.scene.objects.items()
                        }
                    if index >= 2:
                        samples["total"].append(elapsed)
                        samples["other"].append(elapsed - sum(stages.values()))
                        for name, duration in stages.items():
                            samples[name].append(duration)
                actions = result.canonical_actions.cpu().numpy()
                masks = {k: v.copy() for k, v in perception.masks.items()}
                clean, canvas = captured["clean"], captured["canvas"]
                if captured["is_flip"]:
                    clean = cv2.flip(clean, 1)
                done_prob = captured["done_prob"]
                if reference is None:
                    reference = {
                        "actions": actions.copy(),
                        "masks": masks,
                        "clean": clean.copy(),
                        "initial_masks": initial_masks,
                        "initial_poses": initial_poses,
                        "done_prob": done_prob,
                    }
                reference_actions = reference["actions"]
                position = np.linalg.norm(
                    actions[:, :3] - reference_actions[:, :3], axis=1
                )
                comparisons = {
                    "initial_mask_iou": mask_iou(
                        initial_masks, reference["initial_masks"]
                    ),
                    "object_translation_delta_m": {
                        k: float(
                            np.linalg.norm(v[:3, 3] - reference["initial_poses"][k][:3, 3])
                        )
                        for k, v in initial_poses.items()
                    },
                    "clean_mae": float(
                        np.abs(clean.astype(float) - reference["clean"]).mean()
                    ),
                    "mask_iou": mask_iou(masks, reference["masks"]),
                    "position_max_m": float(position.max()),
                    "position_mean_m": float(position.mean()),
                    "rotation6d_max_abs": float(
                        np.abs(actions[:, 3:9] - reference_actions[:, 3:9]).max()
                    ),
                    "grasp_max_abs": float(
                        np.abs(actions[:, 9] - reference_actions[:, 9]).max()
                    ),
                    "done_prob": done_prob,
                    "done_prob_delta": done_prob - reference["done_prob"],
                }
                report["variants"][variant] = {
                    "initial_scene_ms": initialization_ms,
                    "variant_setup_s": setup_s,
                    "timings": {k: summary(v) for k, v in samples.items()},
                    "comparison_to_first_variant": comparisons,
                    "valid_points": valid_points,
                    "erase_arms": erase_arms,
                    **ode_flags,
                    "settings": settings,
                    "precision": precision,
                }
                if args.compare_rtc:
                    delay = args.rtc_delay
                    previous = result
                    continuation = previous.canonical_actions[delay:]
                    rtc_report = {
                        "inference_delay": delay,
                        "execution_horizon": args.rtc_horizon,
                        "prefix_len": len(continuation),
                        "chunk": {
                            "ode_ms": stages["policy_ode"] * 1000,
                            "total_ms": elapsed * 1000,
                            **seam_metrics(actions, continuation.cpu().numpy(), delay),
                        },
                    }
                    stages.clear()
                    torch.cuda.synchronize()
                    rtc_start = time.perf_counter()
                    guided = runner.predict(
                        ObservationSnapshot(features, time.monotonic(), "pick_cube"),
                        mode=ExecutionMode.RTC_GUIDED, inference_delay=delay,
                        model_continuation=(
                            previous.model_actions[delay:]
                            if previous.model_actions is not None
                            else continuation
                        ),
                        canonical_continuation=continuation,
                    )
                    torch.cuda.synchronize()
                    rtc_report["rtc_guided"] = {
                        "ode_ms": stages["policy_ode"] * 1000,
                        "total_ms": (time.perf_counter() - rtc_start) * 1000,
                        **seam_metrics(guided.canonical_actions.cpu().numpy(), continuation.cpu().numpy(), delay),
                    }
                    report["variants"][variant]["rtc_comparison"] = rtc_report
                stem = variant.replace("/", "_")
                np.savez(args.output / f"{stem}.npz", actions=actions, **masks)
                cv2.imwrite(str(args.output / f"{stem}_clean.png"), clean)
                cv2.imwrite(str(args.output / f"{stem}_canvas.png"), canvas)
            except (RuntimeError, ValueError) as exc:
                report["variants"][variant] = {"error": str(exc)}
            print(variant, json.dumps(report["variants"][variant]), flush=True)
            (args.output / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
