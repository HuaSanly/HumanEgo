"""Shared on-disk and pinhole geometry conventions for the stereo stages."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def atomic_write_text(path, content, *, fsync=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False, encoding="utf-8"
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            if fsync:
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value, *, fsync=False):
    atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False,
                                       allow_nan=False) + "\n", fsync=fsync)


def frame_dir(session, idx):
    return Path(session) / "preprocess" / "all_data" / f"{idx:05d}"


def read_image(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise OSError(f"Could not read image: {path}")
    return image


def write_image(path, image):
    path = str(path)
    params = [cv2.IMWRITE_PNG_COMPRESSION, 1] if path.lower().endswith(".png") else []
    if not cv2.imwrite(path, image, params):
        raise OSError(f"Could not write image: {path}")


class AsyncImageWriter:
    """Bound queued images and surface encoding errors before the next stage."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._pending = deque()

    def submit(self, path, image):
        if len(self._pending) >= 4:
            self._pending.popleft().result()
        self._pending.append(self._pool.submit(write_image, path, image))

    def flush(self):
        first_error = None
        while self._pending:
            try:
                self._pending.popleft().result()
            except Exception as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.flush()
        finally:
            self._pool.shutdown()


@lru_cache(maxsize=16)
def _load_snapshot(path, mtime_ns, size):
    from utils.utils_io import load_cfg

    return load_cfg(path)


def load_frame_worker_config(path):
    path = os.path.abspath(path)
    stat = os.stat(path)
    return _load_snapshot(path, stat.st_mtime_ns, stat.st_size)


class FrameWorkerDisconnectedError(RuntimeError):
    pass


def request_frame_worker(process, request, name):
    try:
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.flush()
        line = process.stdout.readline()
        if not line:
            raise EOFError("worker exited without a result")
        response = json.loads(line)
    except (OSError, EOFError, json.JSONDecodeError) as error:
        raise FrameWorkerDisconnectedError(f"{name}: {error}") from error
    if not response.get("ok", False):
        raise RuntimeError(response["error"])
    return response


def wait_for_frame_worker(process, name):
    try:
        for line in process.stdout:
            line = line.strip()
            if line == "READY":
                return
            if line.startswith("{"):
                try:
                    response = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if response.get("ok") is False:
                    raise RuntimeError(f"{name} worker initialization failed: {response['error']}")
        raise RuntimeError(f"{name} worker exited during initialization")
    except BaseException:
        close_frame_worker(process)
        raise


def close_frame_worker(process):
    try:
        if process.poll() is None:
            try:
                process.stdin.write('{"cmd": "exit"}\n')
                process.stdin.flush()
                process.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
                process.wait()
    finally:
        process.stdin.close()
        process.stdout.close()


def is_cuda_failure(error):
    message = str(error).lower()
    return any(marker in message for marker in (
        "cuda out of memory", "outofmemoryerror", "cuda error", "cuda runtime error",
        "cuda failure", "cuda_error", "cublas_status", "cudnn_status", "device-side assert",
        "failed to allocate memory for requested buffer",
    ))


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
