"""Shared on-disk and pinhole geometry conventions for the stereo stages."""

import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def atomic_write_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False, encoding="utf-8"
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False,
                                       allow_nan=False) + "\n")


def frame_dir(session, idx):
    return Path(session) / "preprocess" / "all_data" / f"{idx:05d}"


def read_image(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise OSError(f"Could not read image: {path}")
    return image


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def transform_points(transform, points):
    return np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]


def unproject(uv, depth, K):
    uv = np.asarray(uv)
    pixels = np.concatenate((uv, np.ones((*uv.shape[:-1], 1))), axis=-1)
    return (pixels @ np.linalg.inv(K).T) * np.asarray(depth)[..., None]


def project(points, K):
    pixels = np.asarray(points) @ np.asarray(K).T
    return pixels[..., :2] / np.maximum(pixels[..., 2:], 1e-6)


def median_or_none(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(values)) if values else None
