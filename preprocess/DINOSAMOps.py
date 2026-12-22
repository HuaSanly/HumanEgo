# -*- coding: utf-8 -*-
# @FileName: DINOSAMOps.py

"""
====================================================================================================
Project Aria DINO-SAM2 Persistent Worker Operations (DINOSAMOps.py)
====================================================================================================

Description:
    This module manages a persistent worker subprocess for DINO-SAM2 inference. It utilizes 
    a request-response loop via stdin/stdout to avoid the overhead of re-initializing heavy 
    DINO and SAM2 models for every frame.

Core Functionalities:
    1. Persistent Subprocess Management: Launches and monitors a worker process.
    2. Inter-process Communication: Exchanges JSON-serialized requests and results.
    3. Performance Monitoring: Tracks throughput (FPS), model efficiency, and latency.
    4. Memory Optimization: Configures PyTorch VRAM allocation for background execution.

Technical Specifics:
    - Communication: JSON over non-buffered stdin/stdout.
    - Resource Handling: Automatic cleanup via atexit.
====================================================================================================
"""

import os
import sys
import json
import uuid
import time
import atexit
import tempfile
import subprocess
from contextlib import redirect_stdout
import cv2
import numpy as np

from preprocess_stereo._common import (
    AsyncImageWriter, close_frame_worker, load_frame_worker_config,
    request_frame_worker, wait_for_frame_worker, write_image,
)
from utils.temp_dir import configure_project_temp_dir, get_project_temp_dir

# =========================================================
# Persistent DINOSAM Worker
# =========================================================

_WORKER = None
_MODEL_KEYS = ("dino_model_id", "sam2_repo_id", "sam2_checkpoint_name", "sam2_config")

class _DinoSamWorker:
    """
    Manages a long-running subprocess to perform GPU-intensive segmentation.
    """
    def __init__(self, cfg_path: str, force_cpu: bool = False, *, model_identity=None):
        self.model_identity = model_identity
        env = os.environ.copy()

        # Cumulative statistics
        self.total_frames = 0  
        self.total_prompts = 0
        self.total_time = 0    
        
        # Optimize VRAM allocation to prevent sub-processes from hogging all memory
        env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
        tmp_dir = configure_project_temp_dir()
        env["TMPDIR"] = env["TEMP"] = env["TMP"] = tmp_dir
        if force_cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""

        print(f"║ [DINOSAM] Launching persistent worker subprocess...")
        
        # Use -u to ensure output is unbuffered
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "preprocess.DINOSAMOps", "--worker", "--cfg_path", cfg_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr, # Keep error output visible in main terminal
            text=True,
            bufsize=1,
            env=env,
        )

        wait_for_frame_worker(self.proc, "DINOSAM")
        print("║ [DINOSAM] Worker subprocess is READY.")

    def process(self, image_path, prompts_dict, return_vis=True, *, box_threshold=None, object_top1=False, defer_writes=False):
        """
        Sends a processing request to the persistent worker.
        """
        t_start = time.perf_counter()

        # Temporary path for visualization output (inside repo tmp, bypassing system /tmp)
        tmp_vis = os.path.join(get_project_temp_dir("dinosam"), f"dino_vis_{uuid.uuid4().hex}.png") if return_vis else None

        req = {
            "cmd": "process",
            "image_path": os.fspath(image_path),
            "prompts_dict": prompts_dict,
            "box_threshold": box_threshold,
            "object_top1": bool(object_top1),
            "vis_path": tmp_vis,
            "defer_writes": defer_writes,
        }

        try:
            resp = request_frame_worker(self.proc, req, "DINOSAM")
            vis = cv2.imread(tmp_vis) if tmp_vis is not None else None

            duration = time.perf_counter() - t_start
            self.total_time += duration
            self.total_frames += 1
            self.total_prompts += resp.get("num_prompts", 0)

            if return_vis and vis is None:
                # Return a black placeholder if image reading fails
                vis = np.zeros((640, 1280, 3), dtype=np.uint8)
            
            return vis
        
        finally:
            if tmp_vis is not None and os.path.exists(tmp_vis):
                os.remove(tmp_vis)

    def close(self):
        """
        Signals the worker to exit and cleans up resources.
        """
        close_frame_worker(self.proc)


# =========================================================
# Public APIs
# =========================================================

def _get_worker(cfg_path: str, cfg=None):
    """
    Singleton factory for the persistent worker.
    """
    global _WORKER
    if cfg is None:
        cfg = load_frame_worker_config(cfg_path)
    identity = tuple(cfg[key] for key in _MODEL_KEYS)
    if _WORKER is not None and (_WORKER.model_identity != identity or _WORKER.proc.poll() is not None):
        release_dinosam_worker()
    if _WORKER is None:
        _WORKER = _DinoSamWorker(os.fspath(cfg_path), model_identity=identity)
    return _WORKER


def run_dinosam(*, cfg_path, image_path, prompts_dict=None, return_vis=True, defer_writes=False):
    """
    High-level API for processing multiple prompts on a single image.
    """
    cfg = load_frame_worker_config(cfg_path)
    worker = _get_worker(cfg_path, cfg)
    if prompts_dict is None:
        prompts_dict = cfg.dinosam_prompt
    return worker.process(image_path, dict(prompts_dict), return_vis, box_threshold=cfg.box_threshold,
                          object_top1=bool(getattr(cfg, "object_top1", False)), defer_writes=defer_writes)


def flush_dinosam_writes():
    if _WORKER is not None:
        request_frame_worker(_WORKER.proc, {"cmd": "flush"}, "DINOSAM")


def reset_dinosam_stats():
    if _WORKER is not None:
        _WORKER.total_frames = _WORKER.total_prompts = _WORKER.total_time = 0


def release_dinosam_worker():
    global _WORKER
    worker, _WORKER = _WORKER, None
    if worker is not None:
        worker.close()


atexit.register(release_dinosam_worker)


def print_dinosam_stats():
    """
    Displays a formatted performance report for the segmentation pipeline.
    """
    global _WORKER
    if _WORKER is not None and _WORKER.total_frames > 0:
        total_f = _WORKER.total_frames
        total_p = _WORKER.total_prompts
        total_t = _WORKER.total_time
        
        # Calculate performance metrics
        avg_frame_fps = total_f / total_t
        avg_mask_fps = total_p / total_t 
        ms_per_mask = (total_t / total_p) * 1000 if total_p else 0.0
        
        print(f"╔" + "═"*60)
        print(f"║ [DINOSAM Pipeline Summary]")
        print(f"║ ⚡ Total Frames      : {total_f}")
        print(f"║ ⚡ Total Masks/Prompts: {total_p} (Avg: {total_p/total_f:.1f} per frame)")
        print(f"║ ⚡ Total Time        : {total_t:.2f}s")
        print(f"╠" + "═"*60)
        print(f"║ 🚀 Overall Throughput : {avg_frame_fps:.2f} Frames/sec")
        print(f"║ 🚀 Model Efficiency (FPS)  : {avg_mask_fps:.2f} FPS")
        print(f"║ 🚀 Avg Latency/Mask  : {ms_per_mask:.1f} ms")
        print(f"╚" + "═"*60)

# =========================================================
# Worker process entrypoint (The code below runs in the SUBPROCESS)
# =========================================================

def _worker_loop(cfg_path: str):
    """
    Main loop for the worker subprocess.
    """
    def _send(obj):
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

    try:
        with redirect_stdout(sys.stderr):
            from preprocess.DINOSAM import DINOSAM

            dino = DINOSAM(cfg_path)
        
        # Signal the parent process that initialization is finished
        sys.stdout.write("READY\n")
        sys.stdout.flush()
        
    except Exception as e:
        # If initialization fails, send JSON error and exit
        _send({"ok": False, "error": f"Worker init failed: {str(e)}"})
        sys.exit(1)

    with AsyncImageWriter() as writer:
        for line in sys.stdin:
            try:
                req = json.loads(line)
                if req["cmd"] == "exit":
                    break
                if req["cmd"] == "flush":
                    writer.flush()
                    dino.engine.predictor.reset_predictor()
                    _send({"ok": True})
                    continue

                with redirect_stdout(sys.stderr):
                    vis, count = dino.process_and_save(
                        req["image_path"], req["prompts_dict"], return_vis=req["vis_path"] is not None,
                        box_threshold=req["box_threshold"], object_top1=req.get("object_top1", False),
                        image_writer=writer,
                    )
                if not req["defer_writes"]:
                    writer.flush()
                if req["vis_path"] is not None:
                    if vis is None:
                        vis = np.zeros((640, 1280, 3), dtype=np.uint8)
                    write_image(req["vis_path"], vis)
                _send({"ok": True, "num_prompts": count})
            except Exception as error:
                _send({"ok": False, "error": str(error)})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--cfg_path", type=str, required=True)
    args = parser.parse_args()

    if args.worker:
        configure_project_temp_dir()
        _worker_loop(args.cfg_path)
