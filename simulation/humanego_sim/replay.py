# -*- coding: utf-8 -*-
"""Render an MP4 from a recorded episode (third-person view + the policy's input image)."""
from __future__ import annotations

import json
import os

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np


def _put(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, (org[0] + 1, org[1] + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _draw_policy_overlay(frame, policy_images, t):
    width = frame.shape[1]
    tw = width // 3
    th = int(tw * 3 / 4)
    y = 8
    for side, x, label in (
        ("left", 8, "policy input (left)"),
        ("right", width - tw - 8, "policy input (right)"),
    ):
        if side in policy_images:
            inset = frame[y:y + th, x:x + tw]
            image = policy_images[side]
            if side == "left":
                image = cv2.flip(image, 1)
            inset[:] = cv2.resize(image, (tw, th))
            _put(inset, label, (6, 18), 0.45)
            cv2.rectangle(frame, (x, y), (x + tw, y + th), (255, 255, 255), 1)

    timestamp = f"t = {t:5.1f} s"
    scale, thickness = 0.7, 2
    (text_width, _), _ = cv2.getTextSize(timestamp, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    # Reserve room for the inset borders and text shadow at smaller output sizes.
    max_text_width = width - 2 * (tw + 8) - 8
    if max_text_width <= thickness:
        return
    if text_width > max_text_width:
        scale *= (max_text_width - thickness) / (text_width - thickness)
        (text_width, _), _ = cv2.getTextSize(timestamp, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    _put(frame, timestamp, ((width - text_width) // 2, 28), scale, thick=thickness)


def render_episode_video(env, log_dir: str, out_path: str = None, camera: str = "front_view",
                         size=(960, 720), fps: float = 30, show_policy: bool = True):
    """Replay logged physics with the policy input inset visible by default."""
    with open(os.path.join(log_dir, "episode.json")) as f:
        ep = json.load(f)
    task = ep["meta"].get("task", "serve_bread")
    frames, plog = ep["frames"], ep["policy"] if show_policy else []
    out_path = out_path or os.path.join(log_dir, "episode.mp4")
    W, H = size
    r = mujoco.Renderer(env.m, H, W)
    pol_times = np.array([p["t"] for p in plog]) if plog else np.zeros(0)
    writer = imageio.get_writer(out_path, fps=fps, codec="libx264", quality=7, macro_block_size=8,
                               ffmpeg_params=["-movflags", "+faststart"])
    m, d = env.m, env.d
    last_imgs = {}
    for fr in frames:
        if "qfull" in fr:
            d.qpos[:] = fr["qfull"]
        else:
            for s, q in fr["qpos"].items():
                arm = env.arms[s]
                d.qpos[arm.qadr] = q[:len(arm.qadr)]
                d.qpos[arm.g_qadr] = q[len(arm.qadr)]
            for name, pq in fr["objects"].items():
                env.place_object(name, pq)
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=camera)
        main = np.ascontiguousarray(r.render()[:, :, ::-1])
        # latest policy images at this time
        k = int(np.searchsorted(pol_times, fr["t"], side="right")) - 1
        if k >= 0:
            for s, e in plog[k]["sides"].items():
                if "image" in e:
                    p = os.path.join(log_dir, "policy_view", e["image"])
                    if os.path.exists(p):
                        last_imgs[s] = cv2.imread(p)
        _draw_policy_overlay(main, last_imgs, fr["t"])
        caption = (f"HumanEgo {task} scene preview" if ep["meta"].get("scene_only")
                   else f"HumanEgo {task} policy in simulation")
        _put(main, caption, (12, H - 14), 0.5)
        writer.append_data(main[:, :, ::-1])
    writer.close()
    r.close()
    return out_path
