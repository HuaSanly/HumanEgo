"""Serve-bread adapters for the existing frozen scene × policy-noise evaluator."""
from __future__ import annotations

import copy

import numpy as np

from .env import ServeBreadSim
from . import pick_cube_sampling as sampling_engine


def _sampling_inputs(cfg: dict, sampling: dict) -> tuple[dict, dict]:
    """Reuse box-footprint screening with measured bread/plate bounding boxes."""
    env = ServeBreadSim(cfg, render=False)
    bread, plate = env.meta["objects"]["bread_right"], env.meta["objects"]["plate"]
    adapted = copy.deepcopy(cfg)
    adapted["scene"] = {"objects": {
        "cube": {"kind": "bread", "size": bread["extents"], "pose": cfg["scene"]["single"]["bread"]["pose"]},
        "container": {"kind": "plate", "size": [2 * plate["R"], 2 * plate["R"], plate["H"]],
                      "pose": cfg["scene"]["single"]["plate"]}}}
    mapped = copy.deepcopy(sampling)
    for actual, internal in (("bread", "cube"), ("plate", "container")):
        for suffix in ("xy_jitter", "yaw_jitter_deg"):
            mapped[f"{internal}_{suffix}"] = mapped.pop(f"{actual}_{suffix}")
    return adapted, mapped


def make_trials(cfg: dict, sampling: dict, n: int, scene_seed: int, policy_seeds: list[int]) -> dict:
    adapted, mapped = _sampling_inputs(cfg, sampling)
    manifest = sampling_engine.make_trials(adapted, mapped, n, scene_seed, policy_seeds)
    for trial in manifest["trials"]:
        trial["scene"] = {"bread_right": trial["scene"]["cube"], "plate": trial["scene"]["container"]}
    return manifest


def validate_inputs(cfg: dict, sampling: dict, manifest: dict) -> None:
    if cfg["physics"].get("bread_model") != "soft":
        raise ValueError("serve_bread contact evaluation requires soft bread")
    adapted, mapped = _sampling_inputs(cfg, sampling)
    converted = copy.deepcopy(manifest)
    for trial in converted["trials"]:
        if set(trial["scene"]) != {"bread_right", "plate"}:
            raise ValueError("a serve_bread trial needs exactly bread_right and plate")
        trial["scene"] = {"cube": trial["scene"]["bread_right"], "container": trial["scene"]["plate"]}
    sampling_engine.validate_sampling(mapped)
    sampling_engine.validate_trials(converted, adapted, mapped)


class MeasuredBreadSim(ServeBreadSim):
    """Read-only soft-bread contact telemetry; never feeds the policy or controller."""

    def reset(self, *args, **kwargs):
        self.measuring = False
        super().reset(*args, **kwargs)
        self.initial_bread = self.object_pos("bread_right").copy()
        self.measurements = {"one_pad": False, "both_pads": False, "max_lift": 0.0,
                             "max_lift_duration": 0.0, "max_secure_duration": 0.0,
                             "max_horizontal": 0.0, "min_pinch_distance": float("inf"),
                             "first_close_distance": None, "first_close_delta": None}
        self.lift_duration = self.secure_duration = 0.0
        self.next_measure, self.last_measure = 0.0, 0.0
        self.telemetry = []
        self.measuring = True

    def step(self, n=1):
        for _ in range(n):
            super().step()
            if getattr(self, "measuring", False) and self.t >= self.next_measure:
                self.measure()
                self.next_measure = self.t + 0.01

    def measure(self):
        arm, metrics = self.arms["right"], self.measurements
        bread = self.object_pos("bread_right")
        pinch = self.d.site_xpos[arm.sid].copy()
        forces = np.asarray(arm.pad_forces())
        touching = forces > 0.1
        lift = float(bread[2] - self.initial_bread[2])
        dt = self.t - self.last_measure
        self.last_measure = self.t
        self.lift_duration = self.lift_duration + dt if lift > 0.025 else 0.0
        self.secure_duration = self.secure_duration + dt if lift > 0.025 and touching.all() else 0.0
        metrics["one_pad"] |= bool(touching.any())
        metrics["both_pads"] |= bool(touching.all())
        metrics["max_lift"] = max(metrics["max_lift"], lift)
        metrics["max_lift_duration"] = max(metrics["max_lift_duration"], self.lift_duration)
        metrics["max_secure_duration"] = max(metrics["max_secure_duration"], self.secure_duration)
        if lift > 0.025:
            metrics["max_horizontal"] = max(metrics["max_horizontal"],
                float(np.linalg.norm(bread[:2] - self.initial_bread[:2])))
        distance = float(np.linalg.norm(pinch - bread))
        metrics["min_pinch_distance"] = min(metrics["min_pinch_distance"], distance)
        if arm.gripper_cmd_closed() and metrics["first_close_distance"] is None:
            metrics["first_close_distance"] = distance
            metrics["first_close_delta"] = (pinch - bread).tolist()
        self.telemetry.append({"t": round(self.t, 4), "bread": bread.tolist(), "pinch": pinch.tolist(),
                               "forces": forces.tolist(), "gripper": arm.get_gripper_q()})
