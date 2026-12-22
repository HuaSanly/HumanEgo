"""Batch PICO binocular RGB preprocessing with isolated, SHA256-indexed sessions."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import traceback

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from ._common import (FrameWorkerDisconnectedError, atomic_write_text, frame_dir, is_cuda_failure,
                      read_image, read_json, write_json)
from .StereoRig import HEAD_OFFSET, HEAD_REFERENCE
from utils.temp_dir import configure_project_temp_dir

ROOT = Path(__file__).resolve().parents[1]
VERSION = 1
SOURCE_FILE = "spatial_stereo_source.json"
INDEX_FILE = "spatial_stereo_index.json"
CONFIGS = (
    "StereoRig", "StereoDepth", "StereoHands", "StereoObjectLifter", "StereoQA",
    "AriaCam", "AriaHands", "AriaSlam", "AriaPhases", "DINOSAM", "KptsSelector",
    "CoTracker", "Lama", "VisualKpts", "DatasetGen",
)
DOWNSTREAM = ("indices", "dinosam", "kptsselector", "cotracker", "stereo_object_lifter",
              "lama", "visualkpts", "datasetgen", "stereo_qa")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_settings(cfg_path, task, offset, export_video, backend_override):
    from utils.utils_io import deep_update

    dependencies = {}
    active = set()

    def visit(path):
        path = path.resolve()
        if path in active:
            raise ValueError(f"Circular config reference: {path}")
        raw = path.read_bytes()
        dependencies[str(path)] = hashlib.sha256(raw).hexdigest()
        config = yaml.safe_load(raw) or {}
        active.add(path)
        for key, value in list(config.items()):
            if key.endswith("_path") and isinstance(value, str):
                child = Path(value)
                if not child.is_file():
                    child = path.parent / child
                config[key.replace("_path", "")] = visit(child)
        active.remove(path)
        return config

    base = visit(cfg_path)
    if any(f"{name}_path" not in base or name not in base for name in CONFIGS):
        raise ValueError("Master YAML must reference every stereo and shared-stage config")
    compiled = deep_update(base, visit(cfg_path.parent.parent / "tasks" / f"{task}.yaml"))
    selected = backend_override or compiled["StereoDepth"]["backend"]
    if selected not in ("foundation_stereo", "sgbm"):
        raise ValueError(f"Unknown stereo backend: {selected}")
    if len(offset) != 3 or not np.isfinite(offset).all():
        raise ValueError("Head model offset must have three finite coordinates")
    if compiled["AriaHands"].get("hand_selection", "none") not in ("none", "left", "right", "auto"):
        raise ValueError("Invalid AriaHands.hand_selection")

    model_paths = {}
    if selected == "foundation_stereo":
        model = compiled["StereoDepth"]["foundation_stereo"]
        for key, env in (("repo_path", "FOUNDATION_STEREO_REPO"), ("ckpt_path", "FOUNDATION_STEREO_CKPT")):
            path = model.get(key) or os.environ.get(env)
            model_paths[key] = str(Path(path).expanduser().resolve()) if path else None
    settings = {"version": VERSION, "task": task, "config_files_sha256": dependencies,
                "head_model_offset_m": list(offset), "export_video": export_video,
                "head_model_source": "official_reference_unverified" if tuple(offset) == HEAD_OFFSET
                else "explicit_cli_unverified", "stereo_backend": selected,
                "foundation_stereo_paths": model_paths,
                "object_prompts": compiled["DINOSAM"].get("dinosam_prompt", {})}
    settings["settings_sha256"] = hashlib.sha256(
        json.dumps(settings, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    return settings, _effective_depth_config(compiled["StereoDepth"], settings)


def _effective_depth_config(config, settings):
    options = dict(config)
    options["backend"] = settings["stereo_backend"]
    if settings["foundation_stereo_paths"]:
        options["foundation_stereo"] = {**options["foundation_stereo"],
                                        **settings["foundation_stereo_paths"]}
    return options


def _apply_depth_snapshot(cfg, settings):
    master_path = Path(cfg.StereoDepth_path).with_name("Preprocess.yaml")
    master = yaml.safe_load(master_path.read_bytes())
    depth = _effective_depth_config(master["StereoDepth"], settings)
    master["StereoDepth"] = depth
    cfg.StereoDepth = depth
    atomic_write_text(cfg.StereoDepth_path, yaml.safe_dump(depth, sort_keys=False))
    atomic_write_text(master_path, yaml.safe_dump(master, sort_keys=False))


def _check_prompts(settings):
    prompts = settings["object_prompts"]
    objects = [value for key, value in prompts.items() if key.startswith("obj")]
    if not objects or any(not isinstance(p, str) or not p.strip() or "pretty cat" in p.lower() for p in objects):
        raise ValueError("Task must define real DINOSAM object prompts")
    if not isinstance(prompts.get("arm"), str) or not prompts["arm"].strip():
        raise ValueError("Task must define a DINOSAM arm prompt")


def _finite_transform(value):
    transform = np.asarray(value, dtype=float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-4)):
        raise ValueError("Expected a finite, rigid 4x4 pose")
    return transform


def validate_prepared(session, settings, source_hash, *, require_complete=True):
    session = Path(session)
    prep = session / "preprocess"
    record = read_json(session / SOURCE_FILE)
    if (record.get("version") != VERSION or (require_complete and not record.get("prepare_complete"))
            or record.get("source_sha256") != source_hash or record.get("settings") != settings
            or record.get("depth", {}).get("used") is not False):
        raise ValueError("Prepared source or settings do not match this run")
    config = read_json(prep / "aria_cam_rgb_config.json")
    rig = read_json(prep / "stereo_rig_config.json")
    depth = read_json(prep / "stereo_depth_stats.json")
    hands_diag = read_json(prep / "stereo_hands_diagnostics.json")
    read_json(prep / "aria_phases_results.json")
    snapshot = yaml.safe_load((prep / "cfg" / "StereoDepth.yaml").read_bytes())
    master = yaml.safe_load((prep / "cfg" / "Preprocess.yaml").read_bytes())
    actual_backend = depth["backend"]
    valid_backend = actual_backend == snapshot["backend"] or (
        snapshot["backend"] == "foundation_stereo" and snapshot["fallback_to_sgbm"] and actual_backend == "sgbm"
    )
    if (snapshot != master["StereoDepth"] or snapshot["backend"] != settings["stereo_backend"]
            or depth["requested_backend"] != snapshot["backend"] or not valid_backend
            or record["stereo_backend_used"] != actual_backend):
        raise ValueError("Depth backend differs from compiled config provenance")
    count = config["total_frames"]
    files = sorted(int(p.name) for p in (prep / "all_data").iterdir() if p.is_dir() and p.name.isdigit())
    if (count < 2 or files != list(range(count)) or config["fps"] < 1
            or any(len(rows) != count for rows in (record["frame_mapping"], depth["frames"], hands_diag["frames"]))):
        raise ValueError("Prepared frame count, numbering or diagnostics differ from source mapping")
    height, width = config["h"], config["w"]
    prev_ts, prev_source, valid_hands = None, -1, 0
    has_depth = False
    for idx, mapping in enumerate(record["frame_mapping"]):
        folder = frame_dir(session, idx)
        for name in ("rgb.png", "rgb_right.png"):
            image = read_image(folder / name, cv2.IMREAD_UNCHANGED)
            if image.shape != (height, width, 3) or image.dtype != np.uint8:
                raise ValueError(f"Invalid stereo RGB PNG: {folder / name}")
        depth_image = read_image(folder / "depth_stereo.png", cv2.IMREAD_UNCHANGED)
        if depth_image.shape != (height, width) or depth_image.dtype != np.uint16:
            raise ValueError(f"Invalid stereo depth PNG at frame {idx}")
        has_depth = has_depth or bool(depth_image.any())
        left = read_json(folder / "aria_cam_rgb.json")
        stereo = read_json(folder / "stereo_cam.json")
        hands = read_json(folder / "aria_hands.json")
        ts = left["ts"]
        json_rows = (left, stereo, hands, read_json(folder / "aria_slam.json"),
                     read_json(folder / "aria_phases.json"))
        if (any(row["idx"] != idx or row["ts"] != ts for row in json_rows)
                or depth["frames"][idx]["idx"] != idx or hands_diag["frames"][idx]["idx"] != idx
                or mapping["idx"] != idx or mapping["timestamp_ns"] != ts
                or mapping["source_frame_idx"] <= prev_source or (prev_ts is not None and ts <= prev_ts)):
            raise ValueError(f"Inconsistent prepared frame identity at {idx}")
        if hands != read_json(folder / "hamer_hands.json"):
            raise ValueError(f"Canonical and HaMeR hand data differ at frame {idx}")
        d2w, left_c2d = (_finite_transform(left[key]) for key in ("d2w", "c2d"))
        right_c2d = _finite_transform(stereo["c2d_right"])
        left_c2w, right_c2w = (_finite_transform(row[key]) for row, key in
                               ((left, "c2w"), (stereo, "c2w_right")))
        left_from_right = _finite_transform(stereo["T_left_from_right"])
        if (not np.allclose(left_c2w, d2w @ left_c2d)
                or not np.allclose(right_c2w, d2w @ right_c2d)
                or not np.allclose(left_c2d @ left_from_right, right_c2d)
                or not np.isclose(stereo["baseline_m"], rig["baseline_m"])
                or not np.isclose(stereo["baseline_m"], np.linalg.norm(left_from_right[:3, 3]))
                or not np.allclose(left["k"], config["k"]) or not np.allclose(stereo["k_right"], rig["k_right"])):
            raise ValueError(f"Inconsistent stereo calibration at frame {idx}")
        for metadata, key, name in ((left, "rgb_path", "rgb.png"), (stereo, "rgb_right_path", "rgb_right.png"),
                                    (stereo, "depth_stereo_path", "depth_stereo.png")):
            if (session / metadata[key]).resolve() != (folder / name).resolve():
                raise ValueError(f"Invalid {key} at frame {idx}")
        for side in ("hand_l", "hand_r"):
            pose = (hands.get(side) or {}).get("midpoint_pose_opt_world")
            if pose is not None:
                _finite_transform(pose)
                valid_hands += 1
        prev_ts, prev_source = ts, mapping["source_frame_idx"]
    if not valid_hands:
        raise ValueError("No optimized hand poses remain after hand selection and cleaning")
    if not has_depth:
        raise ValueError("The prepared sequence has no valid stereo depth")
    return record


def validate_training(session):
    session = Path(session)
    prep = session / "preprocess"
    paths = list((prep / "all_data").glob("*/training_data.json"))
    if not paths:
        raise ValueError("No training_data.json generated; check phases, hands and object prompts")
    for name in ("camtriangulator_results.json", "stereo_object_diagnostics.json", "stereo_qa_report.json"):
        read_json(prep / name)
    for name in ("camtriangulator_vis.ply", "camtriangulator_vis.png"):
        if not (prep / name).stat().st_size:
            raise ValueError(f"Empty object visualization: {name}")
    usable = 0
    for path in paths:
        data = read_json(path)
        metadata = data["metadata"]
        camera = read_json(path.with_name("aria_cam_rgb.json"))
        if metadata["idx"] != camera["idx"] or metadata["ts"] != camera["ts"]:
            raise ValueError(f"Inconsistent training frame identity: {path}")
        for name in ("rgb_path", "rgb_WoArm_path", "rgb_WoArm_WArmObjKpts_path", "mask_arm_path", "mask_obj_path"):
            image = Path(data["obs"][name])
            if not image.is_file() or not image.stat().st_size:
                raise ValueError(f"Missing training image or mask: {image}")
        hands, objects = (data["entities"][key] for key in ("hands", "objects"))
        for entity in hands.values():
            _finite_transform(entity["T_hand_to_world"])
            if not 0 <= entity["grasp"] <= 1:
                raise ValueError(f"Invalid grasp state at {path}")
        for entity in objects.values():
            _finite_transform(entity["T_obj_to_world"])
        usable += int(bool(hands and objects))
    if not usable:
        raise ValueError("Training output has no usable hand/object frames")
    return {"training_frames": len(paths), "usable_training_frames": usable}


class SpatialStereoPreprocess:
    """Run one registered recording; shared stages consume the compiled stereo snapshots."""

    def __init__(self, job):
        self.job = job
        self.session = Path(job["session"])
        self.prep = self.session / "preprocess"
        self.source = Path(job["source"])
        self.settings = job["settings"]

    def _compile(self):
        from preprocess.Preprocess import Preprocess

        job = self.job
        self.shared = Preprocess(str(self.session), job["cfg_path"], job["task"],
                                 job["export_video"], export_gif=False, object_window_masks=True)
        self.cfg = self.shared.cfg
        _apply_depth_snapshot(self.cfg, self.settings)

    def _prepare(self):
        import gc
        import torch
        from preprocess.AriaPhases import AriaPhasesGenerator
        from preprocess.AriaSlam import AriaSlamGenerator
        from ._phases import generate_phases
        from .StereoDepth import StereoDepthGenerator
        from .StereoHaMeRHands import StereoHaMeRHandsGenerator
        from .StereoRig import (StereoRig, build_stereo_camera, camera_trajectory,
                                extract_stereo_images_and_metadata, read_recording)

        print("║ [StereoRig] Parsing calibration and decoding stereo RGB", flush=True)
        recording = read_recording(self.source)
        trajectory = camera_trajectory(recording, self.settings["head_model_offset_m"])
        rig = StereoRig.from_recording(recording)
        rig_info = extract_stereo_images_and_metadata(self.source, self.session, recording, trajectory, rig)
        rig_cfg = self.cfg.StereoRig
        if rig_cfg.enable_epipolar_check:
            count = len(trajectory["timestamps_ns"])
            sample = np.linspace(0, count - 1, min(count, int(rig_cfg.epipolar_sample_count)), dtype=int)
            pairs = ((read_image(frame_dir(self.session, i) / "rgb.png"),
                      read_image(frame_dir(self.session, i) / "rgb_right.png")) for i in sample)
            rig_info.update(rig.check_epipolar_geometry(
                pairs, epipolar_warn_threshold_px=rig_cfg.epipolar_warn_threshold_px,
                epipolar_min_matches=rig_cfg.epipolar_min_matches, orb_features=rig_cfg.orb_features,
                ransac_threshold_px=rig_cfg.ransac_threshold_px,
            ))
            write_json(self.prep / "stereo_rig_config.json", rig_info)
        depth_stats = StereoDepthGenerator(self.session, rig, self.cfg.StereoDepth,
                                            self.job["export_video"], keep_matcher_loaded=True).run()
        camera = build_stereo_camera(self.session, recording, trajectory)
        generator = StereoHaMeRHandsGenerator(self.session, self.cfg.AriaHands_path,
                                              self.cfg.StereoHands, camera, rig, keep_models_loaded=True)
        hands = generator.run()
        detector = generator.detector_name
        del generator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        slam = AriaSlamGenerator(str(self.session), self.cfg.AriaSlam_path, camera).get_aria_slam()
        slam.save_aria_slam_json()
        phases = generate_phases(AriaPhasesGenerator(str(self.session), self.cfg.AriaPhases_path,
                                                    camera, slam, hands))
        phases.save_aria_phases_json()
        if _sha256(self.source) != self.job["source_sha256"]:
            raise ValueError("Source MP4 changed during preparation")
        record = {
            "version": VERSION, "source": str(self.source), "source_sha256": self.job["source_sha256"],
            "sensor_source": "pico_spatial_mp4", "hand_source": "hamer", "hand_detector": detector,
            "settings": self.settings, "prepare_complete": False, "downstream_complete": False,
            "stereo_backend_used": depth_stats["backend"], "stereo_rig": rig_info,
            "head_model": {"offset_m": self.settings["head_model_offset_m"],
                           "source": self.settings["head_model_source"], "reference": HEAD_REFERENCE},
            "camera_frame": "opencv_x_right_y_down_z_forward",
            "world_frame": "right_handed_z_up_x_initial_heading_y_left",
            "source_to_world": trajectory["source_to_world"].tolist(),
            "cameras": recording.cameras, "depth": recording.depth,
            "rgb_frame_count": len(recording.rgb_timestamps_ns),
            "head_pose_samples": len(recording.head_samples), "timing": trajectory["timing"],
            "frame_mapping": [{"idx": i, "source_frame_idx": int(original), "timestamp_ns": int(ts)}
                              for i, (original, ts) in enumerate(zip(trajectory["source_indices"], camera.tss))],
        }
        write_json(self.session / SOURCE_FILE, record, fsync=True)
        validate_prepared(self.session, self.settings, self.job["source_sha256"], require_complete=False)
        record["prepare_complete"] = True
        write_json(self.session / SOURCE_FILE, record, fsync=True)
        return record

    def _lift_objects(self):
        from .StereoObjectLifter import reset_stereo_object_lifter, run_stereo_object_lifter
        from utils.utils_math import time_it

        @time_it
        def lift():
            reset_stereo_object_lifter()
            images = self.shared.object_centric_image_list
            for idx, image in enumerate(tqdm(images, desc="Stereo object lifting")):
                run_stereo_object_lifter(image, self.cfg.StereoObjectLifter_path, idx, images, str(self.session))

        lift()

    def _qa(self):
        from .StereoQA import generate_stereo_qa_report

        names = ("stereo_rig_config", "stereo_depth_stats", "stereo_hands_diagnostics",
                 "stereo_object_diagnostics")
        generate_stereo_qa_report(self.session, *(read_json(self.prep / f"{name}.json") for name in names),
                                  self.cfg.StereoQA)

    def run(self):
        source_record = self.session / SOURCE_FILE
        if source_record.is_file():
            record = validate_prepared(self.session, self.settings, self.job["source_sha256"])
            if self.job["stage"] == "prepare":
                return
            if record["downstream_complete"]:
                validate_training(self.session)
                return
            self._compile()
        elif self.job["stage"] == "downstream":
            raise ValueError("Downstream requires completed stereo preparation")
        else:
            if self.session.exists() and any(self.session.iterdir()):
                raise ValueError(f"Refusing to overwrite incomplete outputs: {self.session}")
            self._compile()
            record = self._prepare()
        if self.job["stage"] == "prepare":
            return
        summary = read_json(self.prep / "aria_cam_rgb_config.json")
        self.shared.num_total_frames = summary["total_frames"]
        self.cfg.AriaCam.fps = summary["fps"]
        windows = read_json(self.prep / "aria_phases_results.json")["stage_window_check"]["windows"]
        if not any(windows.get(phase) for phase in ("0", "3", "4")):
            raise ValueError("Phase analysis found no object-centric or manipulation window")

        for stage in DOWNSTREAM:
            print(f"\n{'─' * 72}\n║ [SpatialStereo] {self.session.name} · {stage}", flush=True)
            if stage == "stereo_object_lifter":
                self._lift_objects()
            elif stage == "stereo_qa":
                self._qa()
            else:
                getattr(self.shared, f"preprocess_{stage}")()
            if stage == "indices":
                if not self.shared.object_centric_image_list or not self.shared.manip_image_list:
                    raise ValueError("Phase analysis found no usable object-centric or training frames")
                # CoTracker receives the full downstream list. Resolve any negative reference index
                # against the window used by KptsSelector before running CoTracker.
                self.cfg.CoTracker.ref_idx = self.shared.object_centric_image_list.index(
                    self.shared.object_ref_img_path
                )
                snapshot_path = Path(self.cfg.CoTracker_path)
                options = yaml.safe_load(snapshot_path.read_bytes())
                options["ref_idx"] = self.cfg.CoTracker.ref_idx
                atomic_write_text(snapshot_path, yaml.safe_dump(options, sort_keys=False))
                master_path = self.prep / "cfg" / "Preprocess.yaml"
                master = yaml.safe_load(master_path.read_bytes())
                master["CoTracker"] = options
                atomic_write_text(master_path, yaml.safe_dump(master, sort_keys=False))
        record.update(validate_training(self.session), downstream_complete=True)
        write_json(source_record, record, fsync=True)


def _validate_component(task: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", task) or task.endswith("."):
        raise ValueError("task must be one non-empty directory name")


def _load_index(task_dir: Path, task: str) -> dict:
    path = task_dir / INDEX_FILE
    index = read_json(path) if path.is_file() else {"version": VERSION, "task": task, "recordings": []}
    if index.get("version") != VERSION or index.get("task") != task:
        raise ValueError("Unsupported or mismatched spatial_stereo_index.json")
    entries = index["recordings"]
    numbers = [item["number"] for item in entries]
    hashes = [item["source_sha256"] for item in entries]
    if len(set(numbers)) != len(numbers) or len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate recording identities in spatial_stereo_index.json")
    for entry in entries:
        number = entry["number"]
        if not isinstance(number, int) or not 0 <= number <= 999:
            raise ValueError("Invalid recording number in index")
        expected = task_dir / "spatial_stereo" / f"spatial_stereo_{task}_{number:03d}"
        if entry["session"] != str(expected):
            raise ValueError("Index session path differs from fixed task layout")
    return index


def _next_number(task_dir: Path, task: str, index: dict) -> int:
    numbers = [entry["number"] for entry in index["recordings"]]
    pattern = re.compile(rf"spatial_stereo_{re.escape(task)}_(\d{{3}})$")
    for root in (task_dir / "spatial_stereo", task_dir / ".spatial_stereo_failed"):
        if root.is_dir():
            numbers.extend(int(match.group(1)) for path in root.iterdir()
                           if path.is_dir() and (match := pattern.fullmatch(path.name)))
    return max(numbers, default=-1) + 1


def _quarantine(entry: dict, task_dir: Path) -> None:
    session = Path(entry["session"])
    if not session.exists():
        return
    destination = task_dir / ".spatial_stereo_failed" / session.name
    if destination.exists():
        raise FileExistsError(f"Refusing to replace failed output {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    session.rename(destination)
    entry["failed_output"] = str(destination)


def process_batch(args: argparse.Namespace) -> int:
    """Reserve stable identities, then process each source in an isolated worker."""
    _validate_component(args.task)
    input_dir = Path(args.input_dir).expanduser().resolve()
    cfg_path = Path(args.cfg_path).expanduser().resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    sources = sorted((p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"),
                     key=lambda p: p.name)
    if not sources:
        raise ValueError(f"No direct MP4 files in {input_dir}")
    os.chdir(ROOT)
    configure_project_temp_dir()
    for executable in ("ffmpeg", "ffprobe"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"Required executable missing: {executable}")
    settings, depth_cfg = _load_settings(cfg_path, args.task, args.head_model_offset,
                                         args.export_video, args.stereo_backend)
    if args.stage != "prepare":
        _check_prompts(settings)
    task_dir = ROOT / "data" / args.task
    task_dir.mkdir(parents=True, exist_ok=True)
    with _batch_lock(task_dir / ".spatial_stereo.lock"):
        return _process_locked_batch(args, sources, cfg_path, settings, depth_cfg, task_dir)


def _process_locked_batch(args, sources: list[Path], cfg_path: Path, settings: dict, depth_cfg: dict, task_dir: Path) -> int:
    index = _load_index(task_dir, args.task)
    index_path = task_dir / INDEX_FILE
    by_hash = {item["source_sha256"]: item for item in index["recordings"]}
    pending = []
    counts = {"success": 0, "skipped": 0, "failed": 0}
    failures = []

    def report_failure(source: Path, error: str) -> None:
        failures.append({"source": str(source), "error": error})
        counts["failed"] += 1
        print(f"║ [SpatialStereo FAILED] {source.name}: {error}", flush=True)

    for source in sources:
        try:
            source_hash = _sha256(source)
        except OSError as error:
            report_failure(source, str(error))
            continue
        entry = by_hash.get(source_hash)
        if entry is None:
            if args.stage == "downstream":
                report_failure(source, "no prepared recording")
                continue
            number = _next_number(task_dir, args.task, index)
            if number > 999:
                raise ValueError("Stereo sequence capacity exceeded (000–999)")
            session = task_dir / "spatial_stereo" / f"spatial_stereo_{args.task}_{number:03d}"
            entry = {"number": number, "source": str(source), "source_sha256": source_hash,
                     "session": str(session), "settings": settings, "status": "reserved",
                     "prepare_complete": False, "downstream_complete": False, "error": None}
            index["recordings"].append(entry)
            by_hash[source_hash] = entry
            write_json(index_path, index, fsync=True)
        if entry["settings"] != settings:
            report_failure(source, f"settings conflict with {entry['session']}")
            continue
        if entry["status"] in ("failed", "running"):
            if entry["status"] == "running":
                entry["status"] = "failed"
                entry["error"] = "Previous worker was interrupted; manual review required"
                _quarantine(entry, task_dir)
                write_json(index_path, index, fsync=True)
            report_failure(source, "earlier run requires manual review")
            continue
        pending.append((source, entry))
    # A duplicate file in the same input directory must not enqueue its session twice.
    unique = {}
    for source, entry in pending:
        if entry["source_sha256"] in unique:
            counts["skipped"] += 1
        else:
            unique[entry["source_sha256"]] = (source, entry)
    pending = list(unique.values())
    jobs = []
    for source, entry in pending:
        completed = entry["prepare_complete"] if args.stage == "prepare" else entry["downstream_complete"]
        if completed:
            try:
                record = validate_prepared(Path(entry["session"]), settings, entry["source_sha256"])
                if args.stage != "prepare":
                    stats = validate_training(Path(entry["session"]))
                    if not record.get("downstream_complete") or any(record.get(k) != v for k, v in stats.items()):
                        raise ValueError("Completed recording has incomplete downstream results")
                print(f"║ [SpatialStereo SKIP] {source.name} -> {Path(entry['session']).name}", flush=True)
                counts["skipped"] += 1
            except Exception as error:
                report_failure(source, str(error))
                entry["status"], entry["error"] = "failed", str(error)
                _quarantine(entry, task_dir)
                write_json(index_path, index, fsync=True)
            continue
        if args.stage == "downstream" and not entry["prepare_complete"]:
            report_failure(source, "prepare is incomplete")
            continue
        jobs.append((source, entry))
    with _PersistentBatchWorker() as worker:
        if jobs:
            result = worker.run({"preflight": True, "depth_cfg": depth_cfg,
                                 "needs_prepare": any(not e["prepare_complete"] for _, e in jobs)})
            if not result["ok"]:
                index["last_batch"] = {"input_dir": str(sources[0].parent), "stage": args.stage,
                                       **counts, "preflight_error": result["error"]}
                write_json(index_path, index, fsync=True)
                raise RuntimeError(f"Global pipeline preflight failed:\n{result['error']}")
        for position, (source, entry) in enumerate(jobs, 1):
            print(f"║ [SpatialStereo {position}/{len(jobs)}] {source.name} -> {Path(entry['session']).name}", flush=True)
            session = Path(entry["session"])
            if not entry["prepare_complete"] and session.exists():
                entry["status"] = "failed"
                entry["error"] = f"Refusing to overwrite incomplete/unregistered outputs: {session}"
                report_failure(source, entry["error"])
                write_json(index_path, index, fsync=True)
                continue
            entry["status"], entry["error"] = "running", None
            write_json(index_path, index, fsync=True)
            job = {"source": str(source), "source_sha256": entry["source_sha256"], "session": str(session),
                   "settings": settings, "task": args.task, "cfg_path": str(cfg_path),
                   "backend_override": args.stereo_backend,
                   "stage": args.stage, "export_video": args.export_video}
            try:
                result = worker.run(job)
            except KeyboardInterrupt:
                entry["status"], entry["error"] = "failed", "Interrupted by user"
                _quarantine(entry, task_dir)
                write_json(index_path, index, fsync=True)
                raise
            if result["ok"]:
                record = read_json(session / SOURCE_FILE)
                entry.update(status="complete" if record["downstream_complete"] else "prepared",
                             prepare_complete=record["prepare_complete"], downstream_complete=record["downstream_complete"])
                counts["success"] += 1
            else:
                entry["status"], entry["error"] = "failed", result["error"]
                _quarantine(entry, task_dir)
                report_failure(source, result["error"])
            write_json(index_path, index, fsync=True)
    index["last_batch"] = {"input_dir": str(sources[0].parent), "stage": args.stage, **counts,
                           "errors": failures}
    write_json(index_path, index, fsync=True)
    print(f"║ [SpatialStereo batch] success={counts['success']} skipped={counts['skipped']} failed={counts['failed']}", flush=True)
    return 1 if counts["failed"] else 0


@contextmanager
def _batch_lock(path):
    with path.open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another stereo batch is using {path.parent}") from error
        # Closing the descriptor releases the OS lock even after exceptions.
        yield


def _preflight(job):
    from preprocess.Preprocess import Preprocess  # noqa: F401 — validate shared imports

    if not job["needs_prepare"]:
        return
    from preprocess.HaMeRHands import get_cached_hand_models
    from .StereoDepth import get_or_create_stereo_matcher

    _, _, model = get_cached_hand_models()
    if not model.is_available:
        raise RuntimeError("HaMeR unavailable; activate humanego and verify its model dependencies and weights")
    get_or_create_stereo_matcher(job["depth_cfg"])


def _reset_session_state():
    for name, attr in (
        ("preprocess.CoTrackerOffline", "reset_cotracker_offline"),
        ("preprocess.DINOSAMOps", "reset_dinosam_stats"),
        ("preprocess.Lama", "reset_lama_stats"),
        ("preprocess.VisualKpts", "reset_visualkpts"),
        (f"{__package__}.StereoObjectLifter", "reset_stereo_object_lifter"),
        ("preprocess.HaMeRHands", "reset_cached_hand_detectors"),
    ):
        module = sys.modules.get(name)
        if module is not None:
            getattr(module, attr)()


def _release_worker_models():
    for name, attr in (
        ("preprocess.DINOSAMOps", "release_dinosam_worker"),
        ("preprocess.Lama", "release_lama_worker"),
        ("preprocess.CoTrackerOffline", "release_cotracker_offline"),
        ("preprocess.HaMeRHands", "release_cached_hand_models"),
        (f"{__package__}.StereoDepth", "release_cached_stereo_matcher"),
    ):
        release = getattr(sys.modules.get(name), attr, None)
        if release is not None:
            try:
                release()
            except Exception as error:
                print(f"║ [SpatialStereo] WARNING: worker cleanup failed: {error}", file=sys.stderr)


def _execute_worker_job(job):
    if job.get("preflight"):
        _preflight(job)
        return
    settings, _ = _load_settings(
        Path(job["cfg_path"]), job["task"], job["settings"]["head_model_offset_m"],
        job["export_video"], job["backend_override"],
    )
    if settings != job["settings"] or _sha256(job["source"]) != job["source_sha256"]:
        raise ValueError("Source MP4 or configuration changed after batch registration")
    SpatialStereoPreprocess(job).run()
    after, _ = _load_settings(
        Path(job["cfg_path"]), job["task"], job["settings"]["head_model_offset_m"],
        job["export_video"], job["backend_override"],
    )
    if after != settings or _sha256(job["source"]) != job["source_sha256"]:
        raise ValueError("Source MP4 or configuration changed while processing")


def _worker_result(job):
    restart = False
    try:
        try:
            _execute_worker_job(job)
        finally:
            if not job.get("preflight"):
                try:
                    _reset_session_state()
                except Exception:
                    restart = True
                    raise
    except Exception as exc:
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
        return {"ok": False, "error": error,
                "restart": restart or isinstance(exc, FrameWorkerDisconnectedError) or is_cuda_failure(error)}
    return {"ok": True}


def _worker(job, connection):
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if os.name != "nt":
            os.setsid()
        os.chdir(ROOT)
        configure_project_temp_dir()
        if job is not None:
            result = _worker_result(job)
            result.pop("restart", None)
            connection.send(result)
            return
        while True:
            try:
                request = connection.recv()
            except EOFError:
                break
            if request["cmd"] == "shutdown":
                break
            result = _worker_result(request["job"])
            gc.collect()
            connection.send(result)
            if result.get("restart"):
                break
    finally:
        try:
            _release_worker_models()
        finally:
            connection.close()


def _stop_worker(process):
    if os.name == "nt":
        if process.is_alive():
            try:
                result = subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                result = None
            if (result is None or result.returncode) and process.is_alive():
                process.terminate()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            if process.is_alive():
                process.terminate()
        process.join(timeout=3)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            if process.is_alive():
                process.kill()


class _PersistentBatchWorker:
    def __init__(self):
        self.process = None
        self.connection = None

    def _start(self):
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        try:
            self.process = context.Process(target=_worker, args=(None, child))
            self.process.start()
        finally:
            child.close()

    def run(self, job):
        try:
            if self.process is not None and not self.process.is_alive():
                self.close(force=True)
            if self.process is None:
                self._start()
            self.connection.send({"cmd": "run", "job": job})
            result = self.connection.recv()
            if result.pop("restart", False):
                self.close()
            elif result["ok"] and self.process.exitcode not in (None, 0):
                exitcode = self.close(force=True)
                return {"ok": False, "error": f"Worker exit code {exitcode}"}
        except KeyboardInterrupt:
            self.close(force=True)
            raise
        except (EOFError, OSError) as error:
            exitcode = self.close(force=True)
            return {"ok": False, "error": f"Worker exited without a completion result (exit code {exitcode}): {error}"}
        return result

    def close(self, *, force=False):
        process, connection = self.process, self.connection
        self.process = self.connection = None
        exitcode = None
        try:
            if process is not None and process.pid is not None:
                try:
                    if not force and process.is_alive():
                        try:
                            connection.send({"cmd": "shutdown"})
                        except (EOFError, OSError):
                            pass
                        process.join(timeout=15)
                finally:
                    if force or process.exitcode != 0:
                        _stop_worker(process)
                    process.join()
                    exitcode = process.exitcode
        finally:
            if connection is not None:
                connection.close()
            if process is not None:
                process.close()
        return exitcode

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(force=exc_type is KeyboardInterrupt)


def _run_worker(job):
    """Run one job with the same isolation as a batch."""
    with _PersistentBatchWorker() as worker:
        result = worker.run(job)
        exitcode = worker.close()
    if result["ok"] and exitcode:
        return {"ok": False, "error": f"Worker exit code {exitcode}"}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory containing direct PICO SpatialMP4 children")
    parser.add_argument("--task", required=True, help="Task name with a matching stereo task YAML")
    parser.add_argument("--stage", choices=("prepare", "downstream", "all"), default="prepare")
    parser.add_argument("--cfg_path", default=str(ROOT / "cfg/preprocess_stereo/base/PreprocessStereo.yaml"))
    parser.add_argument("--stereo-backend", choices=("foundation_stereo", "sgbm"))
    parser.add_argument("--head-model-offset", type=float, nargs=3, default=HEAD_OFFSET, metavar=("X", "Y", "Z"))
    parser.add_argument("--export-video", action="store_true", help="Export stereo depth and downstream overlay videos")
    args = parser.parse_args()
    try:
        return process_batch(args)
    except KeyboardInterrupt:
        print("║ [SpatialStereo] Batch interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"║ [SpatialStereo] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
