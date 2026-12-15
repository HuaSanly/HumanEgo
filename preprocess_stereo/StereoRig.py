"""PICO SpatialMP4 calibration and left-grid stereo geometry.

MP4 timestamps and head pose conventions follow SpatialVideoPreprocess.
Only the RGB and head tracks contribute samples to this pipeline.
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import tempfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm

from ._common import AsyncImageWriter, frame_dir, read_image, write_json


HEAD_OFFSET = (-0.05057, -0.01874, 0.04309)
HEAD_AXES = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
HEAD_REFERENCE = "https://github.com/Pico-Developer/SpatialMP4/blob/main/README.md"


def _probe(path: Path, *arguments: str) -> dict:
    result = subprocess.run(["ffprobe", "-v", "error", *arguments, "-of", "json", str(path)],
                            check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def _boxes(data: bytes):
    position = 0
    while position < len(data):
        if position + 8 > len(data):
            raise ValueError("Truncated MP4 box header")
        size, kind = struct.unpack_from(">I4s", data, position)
        header_size = 8
        if size == 1:
            if position + 16 > len(data):
                raise ValueError("Truncated extended MP4 box header")
            size = struct.unpack_from(">Q", data, position + 8)[0]
            header_size = 16
        if size == 0:
            size = len(data) - position
        if size < header_size or position + size > len(data):
            raise ValueError("Invalid MP4 box size")
        yield kind, data[position + header_size:position + size]
        position += size


def _find_box(data: bytes, *kinds: bytes) -> bytes:
    for kind, payload in _boxes(data):
        if kind == kinds[0]:
            return _find_box(payload, *kinds[1:]) if len(kinds) > 1 else payload
    raise ValueError(f"Missing MP4 box {kinds[0]!r}")


def _decode_metadata(name: str, payload: bytes) -> Any:
    if name in ("icam", "ecam"):
        start, count = (18, 4) if name == "icam" else (8, 12)
        values = [math.ldexp(struct.unpack_from("<d", payload, start + i * 9 + 1)[0],
                             struct.unpack_from("b", payload, start + i * 9)[0])
                  for i in range(count)]
        return {"view_id": struct.unpack_from(">H", payload, 4)[0] & 1023, "values": values}
    if name == "tbtm":
        return struct.unpack(">Q", payload)[0]
    if name in ("pcrd", "dtac"):
        return struct.unpack_from(">I", payload, 4)[0]
    if name == "ppos":
        return payload[4:].rstrip(b"\0").decode()
    if name == "dstr":
        return _decode_distortion(payload)
    return payload.hex()


def _decode_distortion(payload: bytes) -> dict:
    # A shared box starts with the model immediately after version/flags.
    # View-specific writers may put the view in the first uint16 after flags,
    # with or without two reserved bytes, or in the low view bits of flags.
    for offset in (4, 6, 8):
        fields = payload[offset:].split(b"\0", 2)
        if len(fields) != 3:
            continue
        model, camera, values = fields
        if (not model or not camera or not model.replace(b"_", b"").isalpha()
                or not camera.replace(b"_", b"").replace(b"-", b"").isalnum()
                or len(values) not in (32, 40, 64, 96, 112)):
            continue
        view = None
        if offset > 4:
            view = struct.unpack_from(">H", payload, 4)[0] & 1023
            if offset == 8 and view == 0:
                view = struct.unpack_from(">H", payload, 6)[0] & 1023
        elif int.from_bytes(payload[1:4], "big") & 1023:
            view = int.from_bytes(payload[1:4], "big") & 1023
        return {"view_id": view, "distortion_model": model.decode(),
                "camera_model": camera.decode(),
                "values": list(struct.unpack("<" + "d" * (len(values) // 8), values))}
    raise ValueError("Invalid dstr distortion box")


def _view_distortion(boxes: list[dict], view: int) -> dict:
    if not boxes:
        return {}
    if len(boxes) == 1:
        return boxes[0]
    explicit = {box["view_id"]: box for box in boxes if box["view_id"] is not None}
    shared = [box for box in boxes if box["view_id"] is None]
    if len(explicit) + len(shared) != len(boxes):
        raise ValueError("Duplicate per-view dstr calibration")
    if view in explicit:
        return explicit[view]
    if len(shared) == 1:
        return shared[0]
    if not explicit and len(shared) == 2:
        return shared[view]
    raise ValueError(f"Missing or ambiguous dstr calibration for view {view}")


def _track_metadata(stsd: bytes) -> dict:
    entries = list(_boxes(stsd[8:]))
    raw_entries = [payload for kind, payload in entries if kind == b"raw1"]
    dtmm = any(b"rawC" in payload and b"dtmm" in payload for _, payload in entries)
    if raw_entries or dtmm:
        return {"raw1": bool(raw_entries), "dtmm": dtmm}
    return _sample_metadata(stsd)


def _sample_metadata(data: bytes) -> dict:
    # Sample-entry headers vary; spatial boxes carry their own bounded size.
    metadata = {}
    for name in ("icam", "ecam", "tbtm", "dstr", "pcrd", "dtac", "ppos"):
        position = 0
        while True:
            position = data.find(name.encode(), position)
            if position < 0:
                break
            if position >= 4:
                size = struct.unpack_from(">I", data, position - 4)[0]
                if size >= 8 and position - 4 + size <= len(data):
                    value = _decode_metadata(name, data[position + 4:position - 4 + size])
                    if name in ("icam", "ecam", "dstr"):
                        metadata.setdefault(name, []).append(value)
                    elif name in metadata:
                        raise ValueError(f"Multiple {name} boxes are not supported")
                    else:
                        metadata[name] = value
            position += 4
    return metadata


def read_spatial_metadata(path: Path) -> list[dict]:
    """Read calibration/sample entries without loading media payloads."""
    path = Path(path)
    with path.open("rb") as stream:
        file_size = path.stat().st_size
        while stream.tell() < file_size:
            position = stream.tell()
            header = stream.read(8)
            if len(header) != 8:
                raise ValueError("Truncated top-level MP4 header")
            size, kind = struct.unpack(">I4s", header)
            header_size = 8
            if size == 1:
                extended = stream.read(8)
                if len(extended) != 8:
                    raise ValueError("Truncated extended MP4 header")
                size = struct.unpack(">Q", extended)[0]
                header_size = 16
            if size == 0:
                size = file_size - position
            if size < header_size or position + size > file_size:
                raise ValueError("Invalid top-level MP4 size")
            if kind == b"moov":
                return [_track_metadata(_find_box(track, b"mdia", b"minf", b"stbl", b"stsd"))
                        for box_kind, track in _boxes(stream.read(size - header_size))
                        if box_kind == b"trak"]
            stream.seek(position + size)
    raise ValueError("MP4 has no moov box")


def _timestamp_ns(pts: int, time_base: str, metadata: dict) -> int:
    if "tbtm" not in metadata:
        raise ValueError("Spatial track is missing tbtm epoch")
    return int(metadata["tbtm"]) * 1000 + round(
        Fraction(pts) * Fraction(time_base) * 1_000_000_000)


def _copy_timing_and_head(path, rgb_index, head_index):
    """Copy the selected streams with all other MOV media samples discarded."""
    with tempfile.TemporaryDirectory(prefix="pico_stereo_") as directory:
        head_path = Path(directory) / "head.bin"
        command = [
            "ffmpeg", "-v", "error", "-nostdin", "-xerror",
            "-copyts", "-copytb", "1", "-copy_unknown", "-discard", "all",
            f"-discard:{rgb_index}", "none", f"-discard:{head_index}", "none", "-i", str(path),
            "-map", f"0:{rgb_index}", "-map", f"0:{head_index}", "-c", "copy", "-copyinkf",
            "-avoid_negative_ts", "disabled", "-f", "framecrc", "pipe:1",
            "-map", f"0:{head_index}", "-c", "copy", "-copyinkf", "-f", "data", str(head_path),
        ]
        result = subprocess.run(command, capture_output=True)
        if result.returncode:
            raise RuntimeError(f"Could not read RGB timing/head stream: {result.stderr.decode(errors='replace')}")
        time_bases, rgb_pts, head_packets = {}, [], []
        for row in result.stdout.decode("utf-8").splitlines():
            if row.startswith("#tb "):
                index, time_base = row[4:].split(":", 1)
                time_bases[int(index)] = time_base.strip()
            elif row and not row.startswith("#"):
                stream, _, pts, _, size, checksum, *options = row.split(",")
                if int(stream) == 0:
                    flags = next((int(item.strip()[2:], 16) for item in options
                                  if item.strip().startswith("F=")), 0)
                    if not flags & 0x4:  # AV_PKT_FLAG_DISCARD
                        rgb_pts.append(int(pts))
                elif int(stream) == 1:
                    head_packets.append((int(pts), int(size), int(checksum, 16)))
        if set(time_bases) != {0, 1}:
            raise ValueError("Missing RGB or head time base in FFmpeg packet metadata")
        head_samples, head_pts = [], []
        with head_path.open("rb") as stream:
            for pts, size, checksum in head_packets:
                if size != 56:
                    raise ValueError("Invalid PICO head pose packet size")
                packet = stream.read(size)
                if len(packet) != size or zlib.adler32(packet, 0) != checksum:
                    raise ValueError("Head pose packet differs from FFmpeg timing metadata")
                head_samples.append(struct.unpack("<7d", packet))
                head_pts.append(pts)
            if stream.read(1):
                raise ValueError("Unexpected trailing head pose data")
    return time_bases, sorted(rgb_pts), head_pts, np.asarray(head_samples, dtype=np.float64)


def _calibration(metadata: dict, view: int, size: tuple[int, int]) -> dict:
    intrinsics = [item["values"] for item in metadata.get("icam", []) if item["view_id"] == view]
    extrinsics = [item["values"] for item in metadata.get("ecam", []) if item["view_id"] == view]
    if len(intrinsics) != 1 or len(extrinsics) != 1:
        raise ValueError(f"Missing or ambiguous camera calibration for view {view}")
    fx, fy, cx, cy = intrinsics[0]
    transform = np.eye(4)
    transform[:3] = np.asarray(extrinsics[0]).reshape(3, 4)
    rotation = transform[:3, :3]
    if (not np.isfinite(transform).all() or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(rotation), 1., atol=1e-5)):
        raise ValueError("Camera extrinsic is not a finite proper rigid transform")
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError("Invalid camera intrinsics")
    distortion = _view_distortion(metadata.get("dstr", []), view)
    if distortion and distortion.get("distortion_model") != "brown":
        raise ValueError("Only Brown pinhole distortion is supported")
    coefficients = distortion.get("values", [0.] * 5)
    if len(coefficients) not in (4, 5, 8, 12, 14) or not np.isfinite(coefficients).all():
        raise ValueError("Invalid Brown distortion coefficients")
    return {"resolution": list(size), "k": [[fx, 0., cx], [0., fy, cy], [0., 0., 1.]],
            "d": coefficients, "c2d": transform.tolist()}


@dataclass
class SpatialRecording:
    streams: list[dict]
    metadata: list[dict]
    rgb_index: int
    head_index: int
    rgb_timestamps_ns: np.ndarray
    head_timestamps_ns: np.ndarray
    head_samples: np.ndarray
    cameras: dict
    depth: dict


def read_recording(path: Path) -> SpatialRecording:
    """Read this PICO format's original timestamps, poses and calibration."""
    path = Path(path)
    metadata = read_spatial_metadata(path)
    streams = _probe(path, "-show_streams")["streams"]
    if len(streams) != len(metadata):
        raise ValueError("MP4/ffprobe track order differs")
    rgb = [i for i, item in enumerate(metadata) if len(item.get("icam", [])) == 2
           and streams[i].get("codec_type") == "video"
           and streams[i].get("codec_tag_string") != "raw1" and not item.get("dtmm")]
    head = [i for i, item in enumerate(metadata)
            if item.get("ppos") == "head" and streams[i].get("codec_tag_string") != "raw1"]
    if len(rgb) != 1 or len(head) != 1:
        raise ValueError("Expected one calibrated stereo RGB track and one head pose track")
    rgb_index, head_index = rgb[0], head[0]
    if metadata[head_index].get("pcrd") != 3 or metadata[head_index].get("dtac") != 9:
        raise ValueError("Unsupported PICO head format: expected pcrd=3/dtac=9")
    width, height = streams[rgb_index]["width"], streams[rgb_index]["height"]
    if width <= 0 or width % 2 or height <= 0:
        raise ValueError("Invalid side-by-side stereo dimensions")
    cameras = {side: _calibration(metadata[rgb_index], view, (width // 2, height))
               for view, side in enumerate(("left", "right"))}
    time_bases, rgb_pts, head_pts, head_samples = _copy_timing_and_head(path, rgb_index, head_index)
    head_times = np.array([_timestamp_ns(pts, time_bases[1], metadata[head_index])
                           for pts in head_pts], dtype=np.int64)
    if len(head_times) < 2 or not np.isfinite(head_samples).all() or np.any(np.diff(head_times) <= 0):
        raise ValueError("Head poses need finite samples and strictly increasing timestamps")
    if np.any(np.abs(np.linalg.norm(head_samples[:, 3:], axis=1) - 1.) > 1e-3):
        raise ValueError("Head quaternions must have unit norm (tolerance 0.001)")
    # PICO uses one RGB access unit per MP4 sample. Sort by PTS for B-frames,
    # and leave the only RGB decode to the image extraction pass.
    rgb_times = np.array([_timestamp_ns(pts, time_bases[0], metadata[rgb_index])
                          for pts in rgb_pts], dtype=np.int64)
    if len(rgb_times) < 2 or np.any(np.diff(rgb_times) <= 0):
        raise ValueError("RGB timestamps must be strictly increasing")
    depth_tracks = [
        {"stream_index": i, "raw1": stream.get("codec_tag_string") == "raw1" or
         metadata[i].get("raw1", False), "dtmm": metadata[i].get("dtmm", False)}
        for i, stream in enumerate(streams)
        if stream.get("codec_tag_string") == "raw1" or metadata[i].get("raw1") or metadata[i].get("dtmm")
    ]
    depth = {"present": bool(depth_tracks), "used": False, "tracks": depth_tracks}
    return SpatialRecording(streams, metadata, rgb_index, head_index, rgb_times,
                            head_times, head_samples, cameras, depth)


def camera_trajectory(recording: SpatialRecording, offset: Sequence[float]) -> dict:
    """Interpolate head samples, apply HeadToImu, then use a Z-up world."""
    first, last = recording.head_timestamps_ns[[0, -1]]
    selected = np.flatnonzero((recording.rgb_timestamps_ns >= first) &
                              (recording.rgb_timestamps_ns <= last))
    if len(selected) < 2:
        raise ValueError("Fewer than two RGB frames lie inside head pose coverage")
    times = recording.rgb_timestamps_ns[selected]
    # Subtract the integer epoch before converting to seconds for interpolation.
    head_seconds = (recording.head_timestamps_ns - first) / 1e9
    rgb_seconds = (times - first) / 1e9
    position = np.column_stack([np.interp(rgb_seconds, head_seconds, recording.head_samples[:, i])
                                for i in range(3)])
    rotation = Slerp(head_seconds, Rotation.from_quat(recording.head_samples[:, 3:]))(rgb_seconds).as_matrix()
    device = np.repeat(np.eye(4)[None], len(times), axis=0)
    device[:, :3, :3] = HEAD_AXES @ rotation @ HEAD_AXES.T
    device[:, :3, 3] = (position - np.einsum("nij,j->ni", rotation, offset)) @ HEAD_AXES.T
    c2d = np.asarray(recording.cameras["left"]["c2d"])
    camera0 = device[0] @ c2d
    up = HEAD_AXES @ np.array([0., 1., 0.])
    forward = camera0[:3, 2] - up * np.dot(up, camera0[:3, 2])
    if np.linalg.norm(forward) < 1e-6:
        raise ValueError("Initial camera heading is vertical; cannot define horizontal world X")
    forward /= np.linalg.norm(forward)
    source_to_world = np.eye(4)
    source_to_world[:3, :3] = np.stack((forward, np.cross(up, forward), up))
    source_to_world[:3, 3] = -source_to_world[:3, :3] @ camera0[:3, 3]
    d2w = source_to_world @ device
    intervals = np.diff(times) / 1e9
    nominal_period = float(np.median(np.diff(recording.rgb_timestamps_ns)) / 1e9)
    fps = int(math.floor(1. / nominal_period + 0.5))
    if fps < 1:
        raise ValueError("Invalid nominal RGB frame rate")
    return {"source_indices": selected, "timestamps_ns": times, "c2d": c2d,
            "d2w": d2w, "c2w": d2w @ c2d, "source_to_world": source_to_world,
            "fps": fps, "timing": {"nominal_fps": fps,
                "min_interval_ms": float(intervals.min() * 1000),
                "median_interval_ms": float(np.median(intervals) * 1000),
                "max_interval_ms": float(intervals.max() * 1000),
                "estimated_dropped_frames": int(np.maximum(np.rint(intervals / nominal_period) - 1, 0).sum()),
                "head_max_gap_ms": float(np.diff(recording.head_timestamps_ns).max() / 1e6)}}


def _read_exact(stream, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise ValueError(f"Decoded RGB ended early ({len(data)}/{size} bytes)")
        data.extend(chunk)
    return bytes(data)


class DiskFrames(Sequence):
    """Supply real AriaCamData objects while keeping only one PNG in memory."""

    def __init__(self, frames: list, session: Path):
        self.frames = frames
        self.session = session

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        frame = self.frames[index]
        path = self.session / "preprocess" / "all_data" / f"{frame.idx:05d}" / "rgb.png"
        image = read_image(path)
        if image.shape != (frame.h, frame.w, 3):
            raise ValueError(f"Missing or invalid RGB image: {path}")
        return replace(frame, img=image)


def build_stereo_camera(session: Path, recording: SpatialRecording, trajectory: dict):
    from preprocess.AriaCamTypes import AriaCam, AriaCamData

    calibration = recording.cameras["left"]
    width, height = calibration["resolution"]
    k = np.asarray(calibration["k"])
    camera = AriaCam(mps_path=str(session))
    camera.tss = trajectory["timestamps_ns"].tolist()
    camera.fps = trajectory["fps"]
    camera.first_ts = camera.tss[0]
    camera.w, camera.h = width, height
    camera.k, camera.d, camera.c2d = k, np.zeros(5), trajectory["c2d"]
    camera.fov = math.degrees(2 * math.atan(height / (2 * k[1, 1])))
    frames = [AriaCamData(idx=i, ts=ts, w=width, h=height, k=k, d=camera.d,
                         fov=camera.fov, c2d=camera.c2d, d2w=trajectory["d2w"][i],
                         c2w=trajectory["c2w"][i]) for i, ts in enumerate(camera.tss)]
    camera.cam = DiskFrames(frames, session)
    return camera


class StereoRig:
    """Horizontal, positive-disparity stereo in optical camera coordinates."""

    def __init__(self, k_left, d_left, c2d_left, k_right, d_right, c2d_right, resolution):
        self.k_left, self.k_right = (np.asarray(k, dtype=float) for k in (k_left, k_right))
        self.d_left, self.d_right = (np.asarray(d, dtype=float) for d in (d_left, d_right))
        self.c2d_left, self.c2d_right = (
            np.asarray(t, dtype=float) for t in (c2d_left, c2d_right)
        )
        self.resolution = tuple(resolution)
        self.T_right_to_left = np.linalg.inv(self.c2d_left) @ self.c2d_right
        self.T_left_to_right = np.linalg.inv(self.T_right_to_left)
        self.baseline_m = float(np.linalg.norm(self.T_right_to_left[:3, 3]))
        if not np.isfinite(self.baseline_m) or self.baseline_m < 1e-6:
            raise ValueError("Stereo baseline is missing or degenerate")

        rotation = np.ascontiguousarray(self.T_left_to_right[:3, :3], dtype=np.float64)
        translation = np.ascontiguousarray(self.T_left_to_right[:3, 3], dtype=np.float64).reshape(3, 1)
        tx, ty, tz = translation.ravel()
        skew = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
        self.F_lr = np.linalg.inv(self.k_right).T @ skew @ rotation @ np.linalg.inv(self.k_left)
        zero = np.zeros((5, 1), dtype=np.float64)
        self.R1, self.R2, self.P1, self.P2, self.Q, _, _ = cv2.stereoRectify(
            np.ascontiguousarray(self.k_left, dtype=np.float64), zero,
            np.ascontiguousarray(self.k_right, dtype=np.float64), zero,
            self.resolution, rotation, translation,
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
        )
        self.focal_baseline_px_m = abs(float(self.P2[0, 3]))
        if self.P2[0, 3] >= 0 or self.focal_baseline_px_m < 1e-6:
            raise ValueError("Expected horizontal stereo with the right eye on positive left X")
        self.rect_map_l = cv2.initUndistortRectifyMap(
            self.k_left, zero, self.R1, self.P1, self.resolution, cv2.CV_32FC1
        )
        self.rect_map_r = cv2.initUndistortRectifyMap(
            self.k_right, zero, self.R2, self.P2, self.resolution, cv2.CV_32FC1
        )
        width, height = self.resolution
        y, x = np.indices((height, width), dtype=np.float64)
        rays = np.stack((x, y, np.ones_like(x)), axis=-1)
        rect_rays = rays @ (self.R1 @ np.linalg.inv(self.k_left)).T
        pixels = rect_rays @ self.P1[:, :3].T
        self.unrect_z_scale = rect_rays[..., 2].astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            coords = pixels[..., :2] / pixels[..., 2:]
        visible = (self.unrect_z_scale > 0) & np.isfinite(coords).all(axis=-1)
        coords[~visible] = -1
        self.unrect_map_x = np.ascontiguousarray(coords[..., 0], dtype=np.float32)
        self.unrect_map_y = np.ascontiguousarray(coords[..., 1], dtype=np.float32)

    @classmethod
    def from_recording(cls, recording):
        left, right = (recording.cameras[side] for side in ("left", "right"))
        return cls(left["k"], left["d"], left["c2d"], right["k"], right["d"],
                   right["c2d"], tuple(left["resolution"]))

    def rectify_pair(self, left_undist, right_undist):
        return (cv2.remap(left_undist, *self.rect_map_l, cv2.INTER_LINEAR),
                cv2.remap(right_undist, *self.rect_map_r, cv2.INTER_LINEAR))

    def unrectify_depth_to_left(self, depth_rect_m):
        depth = np.asarray(depth_rect_m, dtype=np.float32)
        if depth.shape != self.resolution[::-1]:
            raise ValueError("Rectified depth dimensions differ from the calibrated image")
        sampled = cv2.remap(depth,
                            self.unrect_map_x, self.unrect_map_y, cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        valid = np.isfinite(sampled) & (sampled > 0) & (self.unrect_z_scale > 0)
        return np.divide(sampled, self.unrect_z_scale, where=valid,
                         out=np.zeros_like(sampled))

    def disparity_to_left_depth(self, disparity_px, valid_mask, min_depth_m, max_depth_m):
        disparity = np.asarray(disparity_px, dtype=np.float32)
        valid = valid_mask & np.isfinite(disparity) & (disparity > 0)
        depth_rect = np.divide(self.focal_baseline_px_m, disparity, where=valid,
                               out=np.zeros_like(disparity))
        depth = self.unrectify_depth_to_left(depth_rect)
        depth[(depth < min_depth_m) | (depth > max_depth_m)] = 0
        return depth

    def sampson_epipolar_error(self, pts_left, pts_right):
        left = np.column_stack((pts_left, np.ones(len(pts_left))))
        right = np.column_stack((pts_right, np.ones(len(pts_right))))
        lines_r, lines_l = left @ self.F_lr.T, right @ self.F_lr
        numerator = np.abs(np.sum(right * lines_r, axis=1))
        denominator = np.sqrt(np.sum(lines_r[:, :2] ** 2 + lines_l[:, :2] ** 2, axis=1))
        return np.divide(numerator, denominator, where=denominator > 0,
                         out=np.full_like(numerator, np.inf))

    def check_epipolar_geometry(self, frame_pairs, *, epipolar_warn_threshold_px=1.5,
                                epipolar_min_matches=16, orb_features=2000,
                                ransac_threshold_px=2.0):
        detector = cv2.ORB_create(nfeatures=orb_features)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        residuals = []
        for left, right in frame_pairs:
            kp_l, desc_l = detector.detectAndCompute(left, None)
            kp_r, desc_r = detector.detectAndCompute(right, None)
            if desc_l is None or desc_r is None or len(desc_r) < 2:
                continue
            matches = [pair[0] for pair in matcher.knnMatch(desc_l, desc_r, k=2)
                       if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
            if len(matches) < 8:
                continue
            xy_l = np.float32([kp_l[m.queryIdx].pt for m in matches])
            xy_r = np.float32([kp_r[m.trainIdx].pt for m in matches])
            # Screen false feature matches independently of the calibrated F.
            _, inliers = cv2.findFundamentalMat(
                xy_l, xy_r, cv2.FM_RANSAC, ransac_threshold_px, 0.99
            )
            if inliers is not None:
                keep = inliers.ravel().astype(bool)
                errors = self.sampson_epipolar_error(xy_l[keep], xy_r[keep])
                residuals.extend(errors[np.isfinite(errors)])
        enough = len(residuals) >= epipolar_min_matches
        median = float(np.median(residuals)) if enough else None
        p90 = float(np.percentile(residuals, 90)) if enough else None
        ok = median <= epipolar_warn_threshold_px if enough else None
        if ok is not True:
            print(f"║ [StereoRig] WARNING: epipolar check median={median}, matches={len(residuals)}")
        return {"epipolar_median_px": median, "epipolar_p90_px": p90,
                "epipolar_ok": ok, "epipolar_matches": len(residuals)}


def extract_stereo_images_and_metadata(source, session, recording, trajectory, rig):
    width, height = rig.resolution
    selected = {int(original): idx for idx, original in enumerate(trajectory["source_indices"])}
    maps = [
        cv2.initUndistortRectifyMap(k, d, None, k, rig.resolution, cv2.CV_32FC1)
        if np.any(d != 0) else None
        for k, d in ((rig.k_left, rig.d_left), (rig.k_right, rig.d_right))
    ]
    summary = {"total_frames": len(selected), "fps": trajectory["fps"],
               "first_ts": int(trajectory["timestamps_ns"][0]), "w": width, "h": height,
               "k": rig.k_left.tolist(), "d": [0.] * 5, "c2d": rig.c2d_left.tolist()}
    rig_info = {"k_left": rig.k_left.tolist(), "k_right": rig.k_right.tolist(),
                "d_left": rig.d_left.tolist(), "d_right": rig.d_right.tolist(),
                "c2d_left": rig.c2d_left.tolist(), "c2d_right": rig.c2d_right.tolist(),
                "resolution": list(rig.resolution), "T_left_from_right": rig.T_right_to_left.tolist(),
                "T_left_to_right": rig.T_left_to_right.tolist(), "baseline_m": rig.baseline_m,
                "focal_baseline_px_m": rig.focal_baseline_px_m,
                **{key: getattr(rig, key).tolist() for key in ("F_lr", "R1", "R2", "P1", "P2", "Q")}}
    command = ["ffmpeg", "-v", "error", "-nostdin", "-xerror",
               "-noautorotate", "-discard", "all", f"-discard:{recording.rgb_index}", "none",
               "-threads", "4", "-i", str(source),
               "-map", f"0:{recording.rgb_index}", "-an", "-sn", "-dn", "-vsync", "0",
               "-threads", "1", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
    with AsyncImageWriter() as images, tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        try:
            for original in tqdm(range(len(recording.rgb_timestamps_ns)), desc="Stereo RGB"):
                try:
                    raw = _read_exact(process.stdout, 2 * width * height * 3)
                except ValueError as error:
                    errors.seek(0)
                    details = errors.read().decode(errors="replace").strip()
                    raise ValueError(f"{error}. ffmpeg: {details or 'no diagnostic output'}") from error
                if original not in selected:
                    continue
                idx = selected[original]
                image = np.frombuffer(raw, np.uint8).reshape(height, 2 * width, 3)
                folder = frame_dir(session, idx)
                folder.mkdir(parents=True, exist_ok=True)
                for name, eye, remap in zip(("rgb.png", "rgb_right.png"),
                                            (image[:, :width], image[:, width:]), maps):
                    undist = cv2.remap(eye, *remap, cv2.INTER_LINEAR) if remap is not None else eye.copy()
                    images.submit(folder / name, undist)
                d2w = trajectory["d2w"][idx]
                identity = {"idx": idx, "ts": int(trajectory["timestamps_ns"][idx])}
                rel = f"preprocess/all_data/{idx:05d}"
                camera = {key: summary[key] for key in ("fps", "w", "h", "k", "d", "c2d")}
                camera.update(identity, fov=math.degrees(2 * math.atan(height / (2 * rig.k_left[1, 1]))),
                              d2w=d2w.tolist(), c2w=trajectory["c2w"][idx].tolist(),
                              rgb_path=f"{rel}/rgb.png")
                write_json(folder / "aria_cam_rgb.json", camera)
                stereo = {key: rig_info[key] for key in
                          ("k_right", "c2d_right", "T_left_from_right", "baseline_m")}
                stereo.update(identity, c2w_right=(d2w @ rig.c2d_right).tolist(),
                              rgb_right_path=f"{rel}/rgb_right.png",
                              depth_stereo_path=f"{rel}/depth_stereo.png")
                write_json(folder / "stereo_cam.json", stereo)
            if process.stdout.read(1):
                raise ValueError("Decoded RGB has more frames than RGB timestamps")
            if process.wait():
                errors.seek(0)
                raise RuntimeError(f"ffmpeg stereo decode failed: {errors.read().decode(errors='replace')}")
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
            process.wait()
    write_json(Path(session) / "preprocess" / "aria_cam_rgb_config.json", summary)
    write_json(Path(session) / "preprocess" / "stereo_rig_config.json", rig_info)
    return rig_info
