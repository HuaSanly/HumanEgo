"""Disparity backends and metric left-grid depth export."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib import import_module
import importlib
import json
import logging
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from tqdm import tqdm

from ._common import AsyncImageWriter, frame_dir, read_image, read_json, write_json


@dataclass(frozen=True)
class StereoDepthResult:
    disparity_px: np.ndarray  # rectified left pixel grid
    depth_m: np.ndarray      # output left grid, in metres
    valid_mask: np.ndarray   # same grid as depth_m


def encode_depth_mm(depth_m, valid_mask) -> np.ndarray:
    depth = np.asarray(depth_m, dtype=np.float64)
    valid = valid_mask & np.isfinite(depth) & (depth > 0)
    encoded = np.zeros(depth.shape, dtype=np.uint16)
    encoded[valid] = np.rint(np.clip(depth[valid], 0, 65.535) * 1000).astype(np.uint16)
    return encoded


def decode_depth_mm(depth_u16) -> np.ndarray:
    return np.asarray(depth_u16, dtype=np.float32) / np.float32(1000)


def disparity_to_depth(disparity_px, valid_mask, focal_baseline_px_m, min_depth_m,
                       max_depth_m, *, unrectify=None):
    """Convert full-resolution rectified disparity to Z in the output left frame."""
    if not np.isfinite(focal_baseline_px_m) or focal_baseline_px_m <= 0:
        raise ValueError("Stereo focal length times baseline must be positive")
    if not 0 < min_depth_m < max_depth_m <= 65.535:
        raise ValueError("Stereo depth range must fit positive uint16 millimetres")
    disparity = np.asarray(disparity_px, dtype=np.float32)
    valid = valid_mask & np.isfinite(disparity) & (disparity > 0)
    depth = np.divide(float(focal_baseline_px_m), disparity, where=valid,
                      out=np.zeros_like(disparity))
    # PICO exports to its original left grid. BRX images are already rectified.
    if unrectify is not None:
        depth = unrectify(depth)
    depth[(depth < min_depth_m) | (depth > max_depth_m)] = 0
    return depth


def estimate_stereo_depth_mm(matcher, left_rect_rgb, right_rect_rgb, focal_baseline_px_m,
                             cfg, *, unrectify=None):
    """Shared RGB pair to disparity and the exact uint16 depth used by the training reader."""
    disparity, valid = matcher.predict_disparity(left_rect_rgb, right_rect_rgb)
    depth = disparity_to_depth(
        disparity, valid, focal_baseline_px_m, float(cfg["min_depth_m"]),
        float(cfg["max_depth_m"]), unrectify=unrectify,
    )
    return disparity, encode_depth_mm(depth, depth > 0)


def read_depth(path):
    depth = read_image(path, cv2.IMREAD_UNCHANGED)
    if depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError(f"Expected single-channel uint16 stereo depth: {path}")
    return decode_depth_mm(depth)


def _right_coordinates(disparity):
    columns = np.arange(disparity.shape[1])[None, :]
    return columns - np.where(np.isfinite(disparity), disparity, 0)


def _left_right_valid(disparity, reverse, threshold):
    xr = _right_coordinates(disparity)
    in_bounds = (xr >= 0) & (xr <= disparity.shape[1] - 1)
    indices = np.rint(np.clip(xr, 0, disparity.shape[1] - 1)).astype(np.intp)
    sampled = np.take_along_axis(reverse, indices, axis=1)
    return (in_bounds & np.isfinite(disparity) & (disparity > 0)
            & np.isfinite(sampled) & (sampled < 0) & (np.abs(disparity + sampled) <= threshold))


class BaseStereoMatcher(ABC):
    @abstractmethod
    def predict_disparity(self, left_rect_rgb, right_rect_rgb) -> tuple[np.ndarray, np.ndarray]:
        """Return positive left disparity and its validity mask."""

    def release(self):
        """Release backend resources after sequence inference."""


class SGBMStereoMatcher(BaseStereoMatcher):
    backend = "sgbm"

    def __init__(self, cfg):
        count = int(cfg.get("num_disparities", 192))
        block = int(cfg.get("block_size", 5))
        self.scale = float(cfg.get("infer_scale", 1.0))
        if count <= 0 or count % 16 or block <= 0 or block % 2 == 0 or not 0 < self.scale <= 1:
            raise ValueError(
                "SGBM requires positive num_disparities divisible by 16, odd block_size, and 0 < infer_scale <= 1"
            )
        self.count = count
        options = dict(numDisparities=count, blockSize=block, P1=8 * block ** 2, P2=32 * block ** 2,
                       disp12MaxDiff=int(cfg.get("disp12_max_diff", 1)),
                       uniquenessRatio=int(cfg.get("uniqueness_ratio", 10)),
                       speckleWindowSize=int(cfg.get("speckle_window_size", 100)),
                       speckleRange=int(cfg.get("speckle_range", 2)), preFilterCap=31,
                       mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.left = cv2.StereoSGBM_create(minDisparity=0, **options)
        self.right = cv2.StereoSGBM_create(minDisparity=-count, **options)
        self.lr_threshold = float(cfg.get("lr_threshold_px", 1.0))

    def predict_disparity(self, left_rect_rgb, right_rect_rgb):
        height, width = left_rect_rgb.shape[:2]
        left, right = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                       for image in (left_rect_rgb, right_rect_rgb)]
        if self.scale < 1.0:
            sw, sh = max(1, round(width * self.scale)), max(1, round(height * self.scale))
            left = cv2.resize(left, (sw, sh), interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = width, height
        if sw <= self.count:
            raise ValueError("SGBM image width must exceed num_disparities")
        disparity = self.left.compute(left, right).astype(np.float32) / 16
        reverse = self.right.compute(right, left).astype(np.float32) / 16
        reverse[reverse < -self.count] = np.nan
        valid = _left_right_valid(disparity, reverse, self.lr_threshold)
        if (sw, sh) != (width, height):
            # Nearest-neighbor preserves crisp object boundaries without bleeding invalid disparity.
            disparity = cv2.resize(disparity, (width, height), interpolation=cv2.INTER_NEAREST) * (width / sw)
            valid = cv2.resize(valid.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        return disparity, valid

    def release(self):
        self.left = self.right = None


def _foundation_class(repo):
    if repo:
        repo = Path(repo).expanduser().resolve()
        expected = repo / "core" / "foundation_stereo.py"
        if not expected.is_file():
            raise FileNotFoundError(f"Expected the NVlabs FoundationStereo checkout at {repo}")
        sys.path.insert(0, str(repo))
        module = import_module("core.foundation_stereo")
        if Path(module.__file__).resolve() != expected:
            raise ImportError(f"FoundationStereo module is shadowed by {module.__file__}")
        return module.FoundationStereo
    errors = []
    for name in ("foundation_stereo.core.foundation_stereo", "foundation_stereo.foundation_stereo",
                 "foundation_stereo", "FoundationStereo.core.foundation_stereo", "core.foundation_stereo"):
        try:
            return import_module(name).FoundationStereo
        except (ImportError, AttributeError) as error:
            errors.append(f"{name}: {error}")
    raise ImportError("; ".join(errors))


class FoundationStereoMatcher(BaseStereoMatcher):
    backend = "foundation_stereo"

    def __init__(self, cfg):
        self.scale = float(cfg.get("infer_scale", 0.5))
        self.iters = int(cfg.get("valid_iters", 16))
        self.mixed_precision = bool(cfg.get("mixed_precision", True))
        self.lr_check = bool(cfg.get("lr_consistency_check", False))
        self.lr_threshold = float(cfg.get("lr_threshold_px", 1.5))
        if not 0 < self.scale <= 1 or self.iters < 1 or int(cfg.get("batch_size", 1)) != 1:
            raise ValueError("FoundationStereo needs 0 < infer_scale <= 1, valid_iters >= 1 and batch_size=1")
        variant = cfg.get("variant", "vit_small")
        sizes = {"vit_small": "vits", "vit_large": "vitl"}
        if variant not in sizes:
            raise ValueError(f"Unknown FoundationStereo variant: {variant}")

        self.model = None
        self.torch = None
        try:
            checkpoint = cfg.get("ckpt_path") or os.environ.get("FOUNDATION_STEREO_CKPT")
            if not checkpoint:
                raise FileNotFoundError("No local FoundationStereo checkpoint was specified")
            checkpoint = Path(checkpoint).expanduser().resolve()
            model_yaml = checkpoint.with_name("cfg.yaml")
            if not checkpoint.is_file() or not model_yaml.is_file():
                raise FileNotFoundError(f"Expected {checkpoint} and its companion {model_yaml}")
            import torch
            from omegaconf import OmegaConf

            self.torch = torch
            if not torch.cuda.is_available():
                raise RuntimeError("FoundationStereo requires a CUDA-enabled PyTorch environment")
            # NVlabs Utils.py calls importlib.reload(logging) at import time,
            # which disconnects the server's handlers and existing loggers.
            reload_module = importlib.reload
            try:
                importlib.reload = lambda module: module if module is logging else reload_module(module)
                model_class = _foundation_class(
                    cfg.get("repo_path") or os.environ.get("FOUNDATION_STEREO_REPO")
                )
            finally:
                importlib.reload = reload_module
            model_cfg = OmegaConf.load(model_yaml)
            if model_cfg.get("vit_size", sizes[variant]) != sizes[variant]:
                raise ValueError(f"Checkpoint vit_size disagrees with variant {variant}")
            model_cfg.vit_size = sizes[variant]
            model_cfg.mixed_precision = self.mixed_precision
            model_cfg.valid_iters = self.iters
            checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
            # Load cached torch.hub repos (e.g. facebookresearch/dinov2) locally without
            # blocking on GitHub API validation when offline.
            orig_hub_load = torch.hub.load

            def _local_first_hub_load(repo_or_dir, model, *args, **kwargs):
                if kwargs.get("source", "github") == "github" and isinstance(repo_or_dir, str) and "/" in repo_or_dir:
                    hub_dir = Path(torch.hub.get_dir())
                    slug = repo_or_dir.replace("/", "_")
                    for candidate in (hub_dir / f"{slug}_main", hub_dir / f"{slug}_master"):
                        if candidate.is_dir():
                            local_kwargs = {k: v for k, v in kwargs.items() if k not in ("source", "skip_validation", "trust_repo")}
                            return orig_hub_load(str(candidate), model, *args, source="local", **local_kwargs)
                return orig_hub_load(repo_or_dir, model, *args, **kwargs)

            torch.hub.load = _local_first_hub_load
            try:
                self.model = model_class(model_cfg)
            finally:
                torch.hub.load = orig_hub_load
            self.model.load_state_dict(checkpoint_data.get("model", checkpoint_data))
            self.model.to("cuda").eval()
        except Exception as error:
            self.release()
            raise RuntimeError(
                "FoundationStereo unavailable. Set foundation_stereo.repo_path and ckpt_path "
                "(or FOUNDATION_STEREO_REPO and FOUNDATION_STEREO_CKPT), keep cfg.yaml next to "
                f"the matching weights, and verify CUDA/dependencies. Details: {error}"
            ) from error

    def _predict(self, left, right):
        torch = self.torch
        height, width = left.shape[:2]
        size = (max(1, round(width * self.scale)), max(1, round(height * self.scale)))
        sw, sh = size
        dw, dh = (-sw) % 32, (-sh) % 32
        px, py = dw // 2, dh // 2
        tensors = []
        for image in (left, right):
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if size != (width, height) else image
            tensor = torch.from_numpy(np.ascontiguousarray(image)).to("cuda", dtype=torch.float32)
            tensor = tensor.permute(2, 0, 1)[None]
            tensors.append(torch.nn.functional.pad(tensor, (px, dw - px, py, dh - py), mode="replicate"))
        with torch.inference_mode(), torch.autocast("cuda", enabled=self.mixed_precision):
            prediction = self.model(*tensors, iters=self.iters, test_mode=True)
        disparity = prediction.reshape(sh + dh, sw + dw)[py:py + sh, px:px + sw].float().cpu().numpy()
        # Use the actual horizontal scale after rounding the resize dimensions.
        return cv2.resize(disparity, (width, height), interpolation=cv2.INTER_LINEAR) * (width / sw)

    def predict_disparity(self, left_rect_rgb, right_rect_rgb):
        disparity = self._predict(left_rect_rgb, right_rect_rgb)
        if self.lr_check:
            # Flipping both swapped inputs preserves the model's positive-disparity convention.
            reverse = -self._predict(right_rect_rgb[:, ::-1], left_rect_rgb[:, ::-1])[:, ::-1]
            return disparity, _left_right_valid(disparity, reverse, self.lr_threshold)
        valid = np.isfinite(disparity) & (disparity > 0) & (_right_coordinates(disparity) >= 0)
        return disparity, valid

    def release(self):
        self.model = None
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def create_stereo_matcher(cfg):
    backend = cfg.get("backend", "foundation_stereo")
    if backend == "sgbm":
        return SGBMStereoMatcher(cfg.get("sgbm", {}))
    if backend != "foundation_stereo":
        raise ValueError(f"Unknown stereo backend: {backend}")
    try:
        return FoundationStereoMatcher(cfg.get("foundation_stereo", {}))
    except RuntimeError as error:
        if not cfg.get("fallback_to_sgbm", False):
            raise
        print(f"║ [StereoDepth] WARNING: {error} Falling back to SGBM.", flush=True)
    return SGBMStereoMatcher(cfg.get("sgbm", {}))


_MATCHER_CACHE = None


def get_or_create_stereo_matcher(cfg):
    global _MATCHER_CACHE
    key = json.dumps(cfg, sort_keys=True)
    if _MATCHER_CACHE is None or _MATCHER_CACHE[0] != key:
        release_cached_stereo_matcher()
        _MATCHER_CACHE = (key, create_stereo_matcher(cfg))
    return _MATCHER_CACHE[1]


def release_cached_stereo_matcher():
    global _MATCHER_CACHE
    cached, _MATCHER_CACHE = _MATCHER_CACHE, None
    if cached is not None:
        cached[1].release()


class StereoDepthGenerator:
    def __init__(self, session, rig, cfg, export_video=False, *, keep_matcher_loaded=False):
        self.session = Path(session)
        self.rig = rig
        self.cfg = cfg
        self.export_video = export_video
        self.keep_matcher_loaded = keep_matcher_loaded

    def run(self):
        # Keep importing the shared stereo API independent of torch.
        from utils.utils_math import time_it

        return time_it(type(self)._run)(self)

    def _run(self):
        cfg = self.cfg
        min_d, max_d = float(cfg["min_depth_m"]), float(cfg["max_depth_m"])
        if not 0 < min_d < max_d <= 65.535:
            raise ValueError("Stereo depth range must fit positive uint16 millimetres")
        if not all(cfg.get(key, True) for key in ("depth_unit_mm", "keep_right_rgb", "keep_stereo_depth")):
            raise ValueError("Stereo preparation requires permanent right RGB and uint16 millimetre depth")
        prep = self.session / "preprocess"
        summary = read_json(prep / "aria_cam_rgb_config.json")
        width, height = self.rig.resolution
        load_matcher = get_or_create_stereo_matcher if self.keep_matcher_loaded else create_stereo_matcher
        matcher = load_matcher(cfg)
        writer = None
        histogram = np.zeros(65536, dtype=np.int64)
        frames = []
        try:
            print(f"║ [StereoDepth] {matcher.backend} on {summary['total_frames']} stereo pairs")
            if self.export_video:
                path = prep / "vis" / "stereo_depth_vis.mp4"
                path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         summary["fps"], (width * 2, height))
                if not writer.isOpened():
                    raise OSError(f"Could not open stereo depth video: {path}")
            with AsyncImageWriter() as images:
                for idx in tqdm(range(summary["total_frames"]), desc="Stereo depth"):
                    folder = frame_dir(self.session, idx)
                    left = read_image(folder / "rgb.png")
                    right = read_image(folder / "rgb_right.png")
                    left_rect, right_rect = self.rig.rectify_pair(left, right)
                    _, encoded = estimate_stereo_depth_mm(
                        matcher, cv2.cvtColor(left_rect, cv2.COLOR_BGR2RGB),
                        cv2.cvtColor(right_rect, cv2.COLOR_BGR2RGB),
                        self.rig.focal_baseline_px_m, cfg,
                        unrectify=self.rig.unrectify_depth_to_left,
                    )
                    images.submit(folder / "depth_stereo.png", encoded)
                    valid = encoded != 0
                    histogram += np.bincount(encoded.ravel(), minlength=65536)
                    frames.append({"idx": idx, "valid_ratio": float(valid.mean()),
                                   "median_depth_m": float(np.median(encoded[valid]) / 1000) if valid.any() else None})
                    if writer is not None:
                        depth = decode_depth_mm(encoded)
                        fraction = np.clip((depth - min_d) / (max_d - min_d), 0, 1)
                        colors = cv2.applyColorMap(np.uint8(255 * (1 - fraction)), cv2.COLORMAP_TURBO)
                        colors[~valid] = 0
                        writer.write(np.hstack((left, colors)))
        finally:
            if writer is not None:
                writer.release()
            if not self.keep_matcher_loaded:
                matcher.release()

        count = int(histogram[1:].sum())
        cumulative = np.cumsum(histogram[1:])

        def percentile(p):
            if not count:
                return None
            rank = (count - 1) * p
            lo, hi = np.searchsorted(cumulative, [int(rank) + 1, int(np.ceil(rank)) + 1])
            return float((lo + 1 + (hi - lo) * (rank % 1)) / 1000)

        stats = {"backend": matcher.backend, "requested_backend": cfg.get("backend", "foundation_stereo"),
                 "mean_valid_ratio": float(np.mean([f["valid_ratio"] for f in frames])),
                 "median_depth_m": percentile(0.5), "p10_depth_m": percentile(0.1),
                 "p90_depth_m": percentile(0.9), "frames": frames}
        write_json(prep / "stereo_depth_stats.json", stats)
        return stats
