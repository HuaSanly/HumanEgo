# -*- coding: utf-8 -*-
"""
EpisodeRunner — HumanEgo's real bimanual inference loop, closed in simulation.

This is `AriaMimic inference/Inference.py: run_bimanual` (independent bimanual:
one single-hand model drives both arms; the left arm sees a horizontally
flipped world) with the hardware replaced by `ServeBreadSim`, and wall-clock
threads replaced by a deterministic sim-time schedule:

    every policy_period  : observe -> clean image + ICT -> released ICTPolicy
                           -> decode -> SimController.update_target
    every 1/control_freq : SimController.tick()   (production async controller)
    every physics step   : SimArm.update()        (driver interpolation + IK)

The policy is the *released* `inference/policy.py: ICTPolicy` loading the
released checkpoint — the simulator never touches the network.
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from .chunk_grasp_assist import assist_grasp_chunk
from .controller import SimController
from .driver import T_to_p
from .env import REPO_ROOT, ServeBreadSim
from .perception import SideObjects, SimPerception, mirror_pose, split_mask_by_x
from .release_assist import ReleaseAssist
from .realtime import RealtimeInference, remaining_plan
from .scene import pick_cube_name, pick_cube_objects
from .withdrawal import SafeWithdrawal

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from inference.data_types import ObjectState  # noqa: E402
from inference.policy import ICTPolicy  # noqa: E402

T_ALIGN_ARIA = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


def _fresh_hand_state():
    return {"is_grasping": False, "latched_obj": None, "T_lock_h2obj": None,
            "has_released": False, "has_ever_grasped": False}


@dataclass
class SideCtx:
    side: str
    is_flip: bool
    objs: SideObjects
    hand: dict = field(default_factory=_fresh_hand_state)
    is_active: bool = False
    is_done: bool = False
    wrap_phase: Optional[str] = None      # None | "open" | "home" | "finished"
    wrap_t0: float = 0.0
    grasp_start_time: Optional[float] = None
    forced_lift_counter: int = 0
    forced_lift_anchor_p_base: Optional[np.ndarray] = None
    pred_done_prob: float = 0.0
    done_reason: str = ""
    reference_anchor: Optional[ObjectState] = None
    withdrawal: Optional[SafeWithdrawal] = None


@dataclass
class EpisodeResult:
    success: bool
    per_side: Dict[str, dict]
    duration: float
    n_policy_steps: int
    wall_time: float
    log_dir: Optional[str] = None
    metrics: Dict[str, float] = field(default_factory=dict)


def load_policy(cfg: dict, device: str = "cuda") -> ICTPolicy:
    pc = cfg["policy"]
    ckpt = os.path.expanduser(pc["ckpt"])
    if not os.path.isabs(ckpt):
        ckpt = os.path.normpath(os.path.join(REPO_ROOT, ckpt))
    torch.manual_seed(int(pc.get("seed", 0)))
    return ICTPolicy({"ckpt": ckpt, "num_inference_steps": int(pc.get("num_inference_steps", 20))}, device=device)


class EpisodeRunner:
    def __init__(self, cfg: dict, policy: Optional[ICTPolicy] = None, device: str = "cuda",
                 env: Optional[ServeBreadSim] = None):
        if cfg.get("scene_only"):
            raise ValueError("This config is a scene preview; use scripts/run_episode.py --config <path> "
                             "to record physics without the serve_bread policy or success metric")
        if cfg.get("execution_mode", "sync") not in ("sync", "realtime"):
            raise ValueError("execution_mode must be sync or realtime")
        self.cfg = cfg
        self.task = cfg.get("task", "serve_bread")
        self.device = device
        self._policy_wall = 0.0
        self.env = env or ServeBreadSim(cfg)
        if self.task == "pick_cube" and cfg.get("mode") == "bimanual":
            missing = [s for s in self.env.sides if f"cube_{s}" not in self.env.obj_names]
            if missing:
                raise ValueError(f"bimanual pick_cube requires a cube for each arm; missing {', '.join(missing)}")
        self.policy = policy or load_policy(cfg, device)
        if self.policy.frame_mode not in ("camera_frame", "anchor_frame") or self.policy.action_mode != "absolute":
            raise NotImplementedError("sim runner supports camera_frame or anchor_frame + absolute checkpoints")
        cc = cfg["control"]
        self.cc = cc
        self.T_align = T_ALIGN_ARIA
        self.anchor_key = "obj1"
        self.forced_lift_height = float(cc.get("forced_lift_height", 0.05))
        self.forced_lift_frames = int(cc.get("forced_lift_frames", 15))
        self.forced_lift_ramp = max(1, int(cc.get("forced_lift_ramp_frames", 5)))
        self.latch_dist = float(cfg.get("perception", {}).get("latch_dist_thresh", 0.20))
        # How the gripper reading becomes the ICT grasp flag. The real loop uses
        # measured gq < 0.5: the real fingers pinch the bread's end flat, so it fires on a
        # held bread. The sim crumb does not squash that far, so "measured_or_stalled" also
        # counts a gripper that finished closing and stalled on an object; "measured" alone
        # never latches the bread (success 52 -> 6 %; README, "Grasp state").
        self.grasp_source = cc.get("grasp_state_source", "measured_or_stalled")
        # parity trace (scripts/parity_test.py): when a dict, run() records the physics state at t = 0
        # and at every control tick, the perception, every policy call and every controller command
        self.trace: Optional[dict] = None

    def _manipulated_body(self, side: str) -> str:
        return pick_cube_name(side, self.env.obj_names) if self.task == "pick_cube" else f"bread_{side}"

    def _static_reference_anchor(self, side: str, so: SideObjects) -> ObjectState:
        label = f"anchor_frame: {side} anchor '{self.anchor_key}'"
        meta = so.objs_meta.get(self.anchor_key)
        if meta is None or self.anchor_key not in so.dynamic_obj_poses:
            raise ValueError(f"{label} is missing from the initial perception")
        points = np.asarray(meta.get("kpts_3d", []), dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3
                or np.isfinite(points).all(axis=1).sum() < 3):
            raise ValueError(f"{label} needs at least three finite 3D keypoints")
        T = np.array(so.T_anchor_in_cam_static, dtype=float, copy=True)
        if (T.shape != (4, 4) or not np.isfinite(T).all()
                or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(T[:3, :3]), 1.0, atol=1e-5)):
            raise ValueError(f"{label} has an invalid static pose matrix")
        return ObjectState(T)

    # ------------------------------------------------------------------
    def _seed_policy_noise(self, seed: int):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        self.policy.noise = torch.randn(self.policy.noise.shape, generator=g).to(self.policy.noise.device)

    def _phys_state(self) -> dict:
        d = self.env.d
        return {k: getattr(d, k).astype(float).tolist() for k in ("qpos", "qvel", "act", "qacc_warmstart")}

    def _trace_tick(self, controller, ctxs, t: float):
        """After a controller tick: what every arm was commanded, and where the breads are."""
        env, out = self.env, {"t": round(t, 6), "sides": {}}
        for s, arm in env.arms.items():
            gs = controller.gs[s]
            lc = controller.last_cmd[s]
            out["sides"][s] = {
                "cmd": None if lc is None else np.asarray(lc, float).tolist(),
                "ee": arm.get_p_in_cam().tolist(), "g_to": float(arm._g_to), "g_cmd": float(arm.g_cmd),
                "skill": gs["state"], "tries": int(gs["tries"]), "wrap": ctxs[s].wrap_phase if s in ctxs else None,
                "grasping": bool(ctxs[s].hand["is_grasping"]) if s in ctxs else False,
                "n_events": len(controller.events[s]), "bread": env.object_pos(self._manipulated_body(s)).tolist(),
                "goal": arm.cinterp.p_goal.tolist(), "mode": arm.mode}
        return out

    def _grasp_val(self, arm) -> float:
        if self.grasp_source == "commanded":
            return 1.0 if arm.gripper_cmd_closed() else 0.0
        closed = arm.get_gripper_q() < 0.5
        if self.grasp_source == "measured_or_stalled":
            closed = closed or arm.gripper_settled_closed()
        return 1.0 if closed else 0.0

    def _perceived_geometry(self, side: str, so) -> dict:
        """What the robot knows about the scene from its own perception at t = 0 (world frame):
        bread centre / long axis / extent from its keypoints, and a place height over the plate."""
        pick_cube = self.task == "pick_cube"
        if pick_cube:
            assist = self.cc.get("grasp_assist", {}) or {}
            if not (assist.get("enabled") and (assist.get("mode") == "chunk" or assist.get("refine", True))):
                return {}
        env, out = self.env, {}
        Tcw = env.T_cam_in_world
        pts = {}
        for key, m in so.objs_meta.items():
            T, kl = np.asarray(m["T_obj_in_cam_static"]), np.asarray(m["kpts_local"]).reshape(-1, 3)
            if side == "left":                       # perception of the left arm lives in the mirrored image
                T, kl = mirror_pose(T), kl * np.array([-1.0, 1.0, 1.0])
            pc = (T[:3, :3] @ kl.T).T + T[:3, 3]
            pts[key] = (Tcw[:3, :3] @ pc.T).T + Tcw[:3, 3]
        b = pts.get("obj2" if pick_cube else self.anchor_key)
        if b is not None and len(b) >= 3:
            c = b.mean(0)
            # centre height: the contour keypoints lie on the visible upper surface, so their mean sits
            # above the centre (+0.25 cm croissant, +0.5 cm danish). Estimate
            # the centre halfway between the table plane and the perceived top.
            if self.cfg.get("perception", {}).get("bread_centre_height", "half_top") == "half_top":
                surface_z = getattr(env, "meta", {}).get("table_surface_z", 0.0)
                c[2] = surface_z + 0.5 * (float(np.sort(b[:, 2])[-3:].mean()) - surface_z)
            xy = b[:, :2] - c[:2]
            ev, evec = np.linalg.eigh(xy.T @ xy)
            a2 = evec[:, np.argmax(ev)]
            a = np.array([a2[0], a2[1], 0.0])
            w = np.array([-a[1], a[0], 0.0])
            out["bread"] = {"c": c.tolist(), "a": a.tolist(), "half_len": float(np.abs(xy @ a2).max()),
                            "half_wid": float(np.abs(xy @ w[:2]).max())}
            if pick_cube:
                # The existing grasp controller uses this legacy key for its pinch geometry.
                # Derive it from perceived obj2 points, never the simulated body's true pose.
                return out
            plate = pts.get("obj2")
            # place height: bread centre height on the table + the plate's floor (rim keypoints - 1.35 cm)
            surface_z = getattr(env, "meta", {}).get("table_surface_z", 0.0)
            floor = float(plate[:, 2].mean()) - 0.0135 - surface_z if plate is not None else 0.0085
            out["place_z"] = float(c[2]) + max(floor, 0.0)
            if plate is not None and len(plate) >= 3:          # the plate's centre and rim radius (horizontal)
                pc = plate[:, :2].mean(0)
                out["plate"] = {"c": pc.tolist(), "r": float(np.linalg.norm(plate[:, :2] - pc, axis=1).mean())}
        return out

    def _side_mask(self, side: str, masks: Optional[dict] = None) -> np.ndarray:
        """This arm's manipulated object in the detector's mask."""
        per = self.perception
        full = (masks or per.detect_masks())[per.split_key]
        if len(self.env.sides) > 1:
            full = split_mask_by_x(full, int(per.W * per.split_x_ratio))[side]
        return full > 0

    def _reperceive(self, side: str, ctx, controller, geoms: dict) -> bool:
        """Before a re-grasp: run the released perception again for this arm once its bread is visible and still
        (the failed grasp may have pushed it, or it dropped elsewhere) and update the grasp skill's bread geometry
        and, with grasp_assist.reperceive = "policy", the policy's object state (the bread's pose and keypoints;
        the plate keeps its t = 0 keypoints, its frame re-oriented to the new bread centre as at t = 0)."""
        so = self._reperceive_observe(side)
        if self.trace is not None:
            self.trace.setdefault("reperceive", []).append({"t": round(controller.t, 6), "side": side, "so": None if so is None else {
                "meta": {k: {"T_static": np.asarray(v["T_obj_in_cam_static"], float).tolist(),
                             "kpts_local": np.asarray(v["kpts_local"], float).tolist()} for k, v in so.objs_meta.items()},
                "dynamic": {k: np.asarray(v, float).tolist() for k, v in so.dynamic_obj_poses.items()},
                "T_anchor_static": np.asarray(so.T_anchor_in_cam_static, float).tolist()}})
        return so is not None and self._reperceive_apply(side, so, ctx, controller, geoms)

    def _reperceive_observe(self, side: str):
        """The camera part: None while the bread is hidden or moving, else the released perception's result."""
        ga = self.cc.get("grasp_assist", {}) or {}
        a0 = self._mask_area0.get(side, 0)
        m, prev = self._side_mask(side), self._rp_mask.get(side)
        self._rp_mask[side] = m
        if a0 <= 0 or np.count_nonzero(m) < float(ga.get("reperceive_visible", 0.6)) * a0:
            return None                                       # still hidden under the hand: try again next tick
        if prev is None or np.count_nonzero(m & prev) < float(ga.get("reperceive_iou", 0.9)) * np.count_nonzero(m | prev):
            return None                                       # still moving (e.g. bouncing after a drop)
        self._rp_mask[side] = None
        return self.perception.estimate_objects(self.env.sides, shared_context=True)[side]

    def _reperceive_apply(self, side: str, so, ctx, controller, geoms: dict) -> bool:
        g = self._perceived_geometry(side, so)
        b = g.get("bread")
        surface_z = getattr(self.env, "meta", {}).get("table_surface_z", 0.0)
        if not b or b["c"][2] - surface_z > 0.06:              # nothing usable, or not lying on the table
            return False
        pl = geoms[side].get("plate")
        if pl and np.linalg.norm(np.subtract(b["c"][:2], pl["c"])) < pl["r"]:
            # it slipped out over the plate and lies on it: served, release and go home instead of re-grasping
            controller.reperceive[side] = None
            controller.events[side].append((round(controller.t, 2), "reperceive:on_plate"))
            ctx.is_done, ctx.done_reason = True, "dropped_on_plate"
            return True
        geoms[side]["bread"] = b
        controller.reperceived(side, b)
        split_key = self.perception.split_key
        if (controller.ga_reperceive == "policy" and split_key in so.objs_meta
                and self.anchor_key in ctx.objs.dynamic_obj_poses):
            from preprocess.OrientAnything import estimate_frame_pca1
            obj, st = ctx.objs, ctx.hand
            obj.objs_meta[split_key] = so.objs_meta[split_key]
            if split_key == self.anchor_key:
                obj.T_anchor_in_cam_static = so.T_anchor_in_cam_static.copy()
                obj.dynamic_obj_poses[self.anchor_key] = so.T_anchor_in_cam_static.copy()
            anchor_center = obj.dynamic_obj_poses[self.anchor_key][:3, 3]
            for k, m in obj.objs_meta.items():
                if k == self.anchor_key or len(m.get("kpts_3d", [])) < 3:
                    continue
                k3d = np.asarray(m["kpts_3d"], float)
                T = estimate_frame_pca1(k3d, is_anchor=False, anchor_center_cam=anchor_center)[0]
                Ti = np.linalg.inv(T)
                obj.objs_meta[k] = dict(m, T_obj_in_cam_static=T, kpts_local=(Ti[:3, :3] @ k3d.T + Ti[:3, 3:4]).T)
                obj.dynamic_obj_poses[k] = T.copy()
            st["latched_obj"], st["T_lock_h2obj"] = None, None    # the hand is empty: nothing rides with it
        return True

    def _apply_forced_lift(self, pt_cam, arm, counter, anchor_p_base):
        if counter <= 0:
            return pt_cam
        elapsed = self.forced_lift_frames - counter + 1
        bias = self.forced_lift_height * min(1.0, elapsed / float(self.forced_lift_ramp))
        pb = arm.p_in_cam_to_p_in_base(pt_cam)
        if self.cc.get("forced_lift_lock_xy", False) and anchor_p_base is not None:
            pb[0], pb[1], pb[2] = anchor_p_base[0], anchor_p_base[1], anchor_p_base[2] + bias
        else:
            pb[2] += bias
        return arm.p_in_base_to_p_in_cam(pb)

    def _start_assisted_release(self, ctx: SideCtx, controller: SimController, t: float):
        """Take ownership before opening so stale policy chunks cannot close the hand."""
        side, arm = ctx.side, self.env.arms[ctx.side]
        controller.muted[side] = True
        controller.clear(side)
        controller.reperceive[side] = None
        ctx.forced_lift_counter = 0
        ctx.hand.update(is_grasping=False, latched_obj=None, T_lock_h2obj=None)
        ctx.is_done, ctx.done_reason = True, "release_assist"
        if ctx.withdrawal is not None:
            self._prepare_release(ctx, controller, t)
            return
        ctx.wrap_phase, ctx.wrap_t0 = "assist_open", t
        arm.move_p(arm.get_p(), duration=0.05)
        arm.open_gripper(goal_time=controller.open_goal_time)
        controller.events[side].append((round(t, 2), "release_assist:open"))

    def _prepare_release(self, ctx, controller, t):
        if ctx.withdrawal.prepare_release(t):
            ctx.wrap_phase, ctx.wrap_t0 = "prepare_release", t
            controller.events[ctx.side].append((round(t, 2), "withdrawal:prepare"))
        else:
            self._withdrawal_blocked(ctx, controller, t)

    def _withdrawal_blocked(self, ctx, controller, t):
        ctx.withdrawal.hold(t)
        ctx.wrap_phase, ctx.wrap_t0 = "blocked", t
        controller.events[ctx.side].append((round(t, 2), "withdrawal:blocked", ctx.withdrawal.reason))

    def _begin_withdrawal(self, ctx, controller, t):
        if ctx.withdrawal.start(t):
            ctx.wrap_phase, ctx.wrap_t0 = "withdraw", t
            controller.events[ctx.side].append((round(t, 2), "withdrawal:start"))
        else:
            self._withdrawal_blocked(ctx, controller, t)

    def _advance_withdrawal(self, ctx, controller, t):
        """Own guarded phases; return False for the legacy/assisted open phases."""
        guard, arm = ctx.withdrawal, self.env.arms[ctx.side]
        if ctx.wrap_phase == "prepare_release":
            guard.preparation_update(t)
            if guard.outcome == "ready_to_open":
                ctx.wrap_phase = "assist_open" if ctx.done_reason == "release_assist" else "guard_open"
                ctx.wrap_t0 = t
                arm.hold_position()
                arm.open_gripper(goal_time=controller.open_goal_time)
                event = "release_assist:open" if ctx.done_reason == "release_assist" else "withdrawal:open"
                controller.events[ctx.side].append((round(t, 2), event))
            elif guard.outcome == "blocked":
                self._withdrawal_blocked(ctx, controller, t)
            return True
        if ctx.wrap_phase == "guard_open":
            if arm.get_gripper_q() >= 0.9 and t - ctx.wrap_t0 >= controller.open_goal_time:
                ctx.hand["has_released"] = True
                self._begin_withdrawal(ctx, controller, t)
            elif t - ctx.wrap_t0 > guard.timeout:
                guard.reason = "open_timeout"
                self._withdrawal_blocked(ctx, controller, t)
            return True
        if ctx.wrap_phase == "withdraw":
            guard.update(t)
            if guard.outcome == "finished":
                ctx.wrap_phase = "finished"
                controller.events[ctx.side].append((round(t, 2), "withdrawal:finished"))
            elif guard.outcome == "blocked":
                self._withdrawal_blocked(ctx, controller, t)
            return True
        return ctx.wrap_phase == "blocked"

    def _advance_assisted_release(self, ctx: SideCtx, assist: ReleaseAssist,
                                  controller: SimController, t: float):
        arm = self.env.arms[ctx.side]
        elapsed = t - ctx.wrap_t0
        if ctx.wrap_phase == "assist_open":
            if elapsed >= controller.open_goal_time and arm.get_gripper_q() >= 0.9:
                ctx.wrap_phase, ctx.wrap_t0 = "assist_settle", t
                ctx.hand["has_released"] = True
                assist.outcome = "settling"
            elif elapsed >= controller.open_goal_time + assist.settle_timeout:
                assist.outcome = "open_timeout"
            else:
                return
        elif ctx.wrap_phase == "assist_settle":
            if self.evaluate({ctx.side: ctx})[ctx.side]["success"]:
                if assist.settled_since is None:
                    assist.settled_since = t
            else:
                assist.settled_since = None
            if assist.settled_since is not None and t - assist.settled_since >= 0.5 - 1e-9:
                assist.outcome = "placed"
            elif elapsed >= assist.settle_timeout:
                assist.outcome = "settle_timeout"
            else:
                return
        else:
            return
        if assist.outcome in ("placed", "open_timeout", "settle_timeout"):
            controller.events[ctx.side].append((round(t, 2), "release_assist:" + assist.outcome))
            if ctx.withdrawal is not None:
                if assist.outcome == "placed":
                    self._begin_withdrawal(ctx, controller, t)
                else:
                    ctx.withdrawal.reason = assist.outcome
                    self._withdrawal_blocked(ctx, controller, t)
                return
            ctx.wrap_phase, ctx.wrap_t0 = "home", t
            arm.go_home(duration=3.0)

    # ------------------------------------------------------------------
    def _run_side(self, ctx: SideCtx, clean_bg: np.ndarray, t: float, *, policy_entry=None):
        """Synchronous policy path, shared with the async observation/decode stages."""
        request = self._prepare_side(ctx, clean_bg, t)
        started = time.perf_counter()
        result = self.policy.infer(*request["inputs"])
        self._policy_wall += time.perf_counter() - started
        return self._finish_side(ctx, request, result, policy_entry=policy_entry)

    def _prepare_side(self, ctx: SideCtx, clean_bg: np.ndarray, t: float):
        """Read simulator state on the physics thread and create detached inputs."""
        env, pol, arm = self.env, self.policy, self.env.arms[ctx.side]
        so, st = ctx.objs, ctx.hand
        reference_anchor = ctx.reference_anchor if pol.frame_mode == "anchor_frame" else None
        if pol.frame_mode == "anchor_frame" and reference_anchor is None:
            raise ValueError(f"anchor_frame: {ctx.side} static reference anchor was not initialized")
        Tr = arm.get_T_ee_in_cam() @ self.T_align
        Tv = mirror_pose(Tr) if ctx.is_flip else Tr
        gv = self._grasp_val(arm)
        is_grasp = gv > 0.5

        # ---- kinematic latching state machine ----
        if not is_grasp:
            st["has_released"] = True
        if is_grasp and not st["is_grasping"] and st["has_released"]:
            st["is_grasping"] = True
            st["has_ever_grasped"] = True
            ctx.forced_lift_counter = self.forced_lift_frames
            ctx.forced_lift_anchor_p_base = arm.get_p()[:3].copy()
            best, bd = None, float("inf")
            for ok, To in so.dynamic_obj_poses.items():
                if self.task == "pick_cube" and ok != "obj2":
                    continue                  # obj1 is the fixed container, not the manipulated block
                dd = float(np.linalg.norm(Tv[:3, 3] - To[:3, 3]))
                if dd < bd:
                    best, bd = ok, dd
            if best and bd < self.latch_dist:
                st["latched_obj"] = best
                st["T_lock_h2obj"] = np.linalg.inv(Tv) @ so.dynamic_obj_poses[best]
            else:
                st["latched_obj"] = None
        elif not is_grasp and st["is_grasping"]:
            st["is_grasping"] = False
            st["latched_obj"] = None
            st["T_lock_h2obj"] = None
        if st["is_grasping"] and st["latched_obj"]:
            so.dynamic_obj_poses[st["latched_obj"]] = Tv @ st["T_lock_h2obj"]

        # ---- idle-done (release over the plate) ----
        if self.task != "pick_cube" and self.cc.get("use_idle_done", False) and st["is_grasping"]:
            if ctx.grasp_start_time is None:
                ctx.grasp_start_time = t
            if t - ctx.grasp_start_time >= float(self.cc.get("idle_time_limit", 3.0)):
                for ok, To in so.dynamic_obj_poses.items():
                    if ok == self.anchor_key:
                        continue
                    if float(np.linalg.norm(Tv[:3, 3] - To[:3, 3])) < float(self.cc.get("idle_dist_threshold", 0.05)):
                        ctx.is_done = True
                        ctx.done_reason = "idle_over_plate"
                        break
        elif not st["is_grasping"]:
            ctx.grasp_start_time = None

        # ---- policy input image ----
        vis = self.perception.make_side_image(ctx.side, so, clean_bg, arm, is_grasp)

        # ---- ICT + inference (released ICTPolicy) ----
        hs = pol.single_hand_side
        objs = {k: ObjectState(v.copy()) for k, v in so.dynamic_obj_poses.items()}
        if pol.frame_mode == "anchor_frame":
            x_ict, mask = pol.build_ict({hs: Tv}, {hs: gv}, objs, self.anchor_key,
                                      reference_anchor=reference_anchor)
        else:
            x_ict, mask = pol.build_ict({hs: Tv}, {hs: gv}, objs, self.anchor_key)
        x_rgb = pol.prepare_image(vis)
        active_K = self.perception.K_flip if ctx.is_flip else self.perception.K
        a_uv = pol.compute_anchor_uv(ObjectState(so.dynamic_obj_poses.get(self.anchor_key, so.T_anchor_in_cam_static)),
                                     active_K, env.W, env.H)
        return {"inputs": (x_rgb, x_ict, mask, a_uv), "vis": vis, "t": t,
                "Tv": Tv, "gv": gv, "reference_anchor": reference_anchor,
                "grasping": st["is_grasping"], "latched": st["latched_obj"]}

    def _finish_side(self, ctx: SideCtx, request: dict, result, *, policy_entry=None):
        """Apply a completed prediction on the physics thread only."""
        env, pol, arm = self.env, self.policy, self.env.arms[ctx.side]
        st, hs = ctx.hand, pol.single_hand_side
        x_rgb, x_ict, mask, a_uv = request["inputs"]
        t, Tv, gv = request["t"], request["Tv"], request["gv"]
        vis, reference_anchor = request["vis"], request["reference_anchor"]
        traj, done_prob = result
        if self.trace is not None:
            p_, o_, g_ = traj[hs]
            self.trace["policy"].append({
                "t": round(t, 6), "side": ctx.side, "gv": gv, "Tv": np.asarray(Tv, float).tolist(),
                "ict": x_ict.detach().cpu().numpy().ravel().astype(float).tolist(),
                "uv": None if a_uv is None else a_uv.detach().cpu().numpy().ravel().astype(float).tolist(),
                "pos": np.asarray(p_, float).tolist(), "o6d": np.asarray(o_, float).tolist(),
                "grasp": np.asarray(g_, float).ravel().tolist(), "done": float(done_prob),
                "latched": st["latched_obj"], "lift": int(ctx.forced_lift_counter),
                "mask": mask.detach().cpu().numpy().ravel().astype(float).tolist()})
            if sum(r["side"] == ctx.side for r in self.trace["policy"]) <= 2:     # the first images, for the browser
                self.trace["policy"][-1]["img"] = (x_rgb[0] * 255).round().byte().cpu().numpy().ravel().tolist()
        ctx.pred_done_prob = done_prob
        if done_prob > float(self.cc.get("done_threshold", 0.8)):
            if not self.cc.get("done_requires_grasp", False) or st["has_ever_grasped"]:
                ctx.is_done = True
                ctx.done_reason = "policy_done"

        # ---- decode (reference frame -> camera frame, absolute) ----
        he = min(int(self.cc.get("exec_horizon", pol.pred_horizon)), pol.pred_horizon)
        pos, o6d, grasp = traj[hs]
        ga = self.cc.get("grasp_assist", {}) or {}
        chunk_mode = ga.get("enabled") and ga.get("mode") == "chunk"
        if chunk_mode:
            grasp = np.asarray(grasp).reshape(-1)
            he = min(he, len(pos), len(o6d), len(grasp))
        raw, valid_steps = [], []
        for k in range(he):
            Tv_k = pol.decode_ee_in_cam(pos[k], o6d[k], reference_anchor, self.T_align)
            Treal = mirror_pose(Tv_k) if ctx.is_flip else Tv_k
            if self.cc.get("target_offset_world"):
                Treal[:3, 3] += env.T_world_in_cam[:3, :3] @ np.asarray(self.cc["target_offset_world"], float)
            pt = T_to_p(Treal)
            pt = self._apply_forced_lift(pt, arm, ctx.forced_lift_counter, ctx.forced_lift_anchor_p_base)
            if not np.any(np.isnan(pt)):
                raw.append(pt)
                valid_steps.append(k)
        if ctx.forced_lift_counter > 0:
            ctx.forced_lift_counter -= 1
        if chunk_mode:
            grasp = grasp[valid_steps]
            geom = self._geoms.get(ctx.side, {}).get("bread")
            if geom is not None and not st["is_grasping"] and arm.get_gripper_q() > 0.5:
                Twc = env.T_world_in_cam
                target_pos = Twc[:3, :3] @ geom["c"] + Twc[:3, 3]
                rotation = self._controller.ga_orientation_world.get(ctx.side)
                target_rot = None if rotation is None else Twc[:3, :3] @ rotation
                raw, grasp, info = assist_grasp_chunk(
                    raw, grasp, target_pos, ga, grasp_threshold=self._controller.grasp_threshold,
                    target_rot_cam=target_rot,
                )
                if info is not None and policy_entry is not None:
                    policy_entry["chunk_grasp_assist"] = info
        pT_world = [(env.T_cam_in_world @ np.append(pt[:3], 1.0))[:3] for pt in raw]
        return raw, grasp, vis, np.array(pT_world), float(done_prob)

    # ------------------------------------------------------------------
    def _intro_drop(self, rng, record_hz: float, drop_h=(0.05, 0.09), t_total: float = 1.6) -> list:
        """Objects appear in mid-air one after another and fall onto the table under physics.
        Recorded with negative time stamps, before perception runs at t = 0."""
        env = self.env
        target = "container" if self.task == "pick_cube" else "plate"
        names = [target] + sorted(n for n in env.obj_names if n != target)
        rest = {n: np.asarray(env.object_pose7(n)) for n in names}
        release = {n: 0.15 + 0.22 * i for i, n in enumerate(names)}
        air = {}
        for n in names:
            q = rest[n].copy()
            q[2] += rng.uniform(*drop_h) if n != target else 0.035
            if n != target:   # a little tilt so the landing looks natural
                from scipy.spatial.transform import Rotation as R
                r0 = R.from_quat([q[4], q[5], q[6], q[3]])
                r1 = R.from_euler("xy", rng.uniform(-12, 12, 2), degrees=True) * r0
                x, y, z, w = r1.as_quat()
                q[3:7] = [w, x, y, z]
            air[n] = q
        frames, t, nxt = [], 0.0, 0.0
        dt = env.dt
        while t < t_total:
            for n in names:
                if t < release[n]:
                    env.place_object(n, air[n])
            if t >= nxt - 1e-9:
                snap = env.snapshot()
                snap["t"] = round(t - t_total, 4)
                snap["grip_cmd"] = {s: float(env.arms[s].g_cmd) for s in env.sides}
                snap["hidden"] = [n for n in names if t < release[n] - 0.12]
                frames.append(snap)
                nxt += 1.0 / record_hz
            env.step()
            t += dt
        env.t = 0.0
        for arm in env.arms.values():
            arm.t = 0.0
            arm._g_t0 = 0.0
        return frames

    def run(self, scene: Optional[dict] = None, seed: int = 0, log_dir: Optional[str] = None,
            record_hz: float = 30.0, save_policy_images: bool = True, verbose: bool = True,
            intro: bool = True, policy_seed: Optional[int] = None) -> EpisodeResult:
        realtime = self.cfg.get("execution_mode", "sync") == "realtime"
        if realtime and self.trace is not None:
            raise ValueError("parity traces require synchronous execution")
        if realtime:
            # Large CPU thread pools can starve the physics/viewer thread, even
            # when the network itself runs on CUDA.
            torch.set_num_threads(1)
            cv2.setNumThreads(1)
        context = RealtimeInference(self.policy) if realtime else nullcontext(None)
        with context as inference:
            return self._run_episode(scene, seed, log_dir, record_hz, save_policy_images,
                                     verbose, intro, policy_seed, inference)

    def _run_episode(self, scene, seed, log_dir, record_hz, save_policy_images,
                     verbose, intro, policy_seed, inference):
        wall0 = time.time()
        self._policy_wall = 0.0
        env, cc = self.env, self.cc
        env.rng = np.random.default_rng(seed)
        noise_seed = int(self.cfg["policy"].get("seed", 0)) + seed if policy_seed is None else int(policy_seed)
        self._episode_seeds = {"env_seed": int(seed), "policy_seed": noise_seed}
        self._seed_policy_noise(noise_seed)
        env.reset(scene, settle=0.0 if intro else 0.4)
        intro_frames = self._intro_drop(np.random.default_rng(seed + 99), record_hz) if intro else []
        sides = env.sides
        self.perception = SimPerception(env, split_x_ratio=float(cc.get("split_x_ratio", 0.5)),
                                        n_init_frames=int(self.cfg.get("perception", {}).get("n_init_frames", 10)),
                                        depth_noise=bool(self.cfg.get("perception", {}).get("depth_noise", True)),
                                        split_key="obj2" if self.task == "pick_cube" else "obj1")
        tr = self.trace
        self._prev_state = None
        if tr is not None:
            tr.update(init_state=self._phys_state(), policy=[], ticks=[], pre=[],
                      noise=self.policy.noise.detach().cpu().numpy().reshape(-1).astype(float).tolist())
        side_objs = self.perception.estimate_objects(sides, shared_context=True)
        if tr is not None:
            tr["perception"] = {s: {"meta": {k: {"T_static": np.asarray(v["T_obj_in_cam_static"], float).tolist(),
                                                 "kpts_local": np.asarray(v["kpts_local"], float).tolist()}
                                             for k, v in so.objs_meta.items()},
                                    "dynamic": {k: np.asarray(v, float).tolist() for k, v in so.dynamic_obj_poses.items()},
                                    "T_anchor_static": np.asarray(so.T_anchor_in_cam_static, float).tolist()}
                                for s, so in side_objs.items()}
        ctxs = {s: SideCtx(side=s, is_flip=(s == "left"), objs=side_objs[s]) for s in sides}
        withdrawal_config = cc.get("withdrawal", {}) or {}
        if withdrawal_config.get("enabled"):
            if self.task != "pick_cube":
                raise ValueError("guarded withdrawal currently supports pick_cube")
            for s, ctx in ctxs.items():
                ctx.withdrawal = SafeWithdrawal(env, s, withdrawal_config)
        if self.policy.frame_mode == "anchor_frame":
            for s, ctx in ctxs.items():
                # Match training's virtual_static_anchor, even if the object moves later.
                ctx.reference_anchor = self._static_reference_anchor(s, ctx.objs)
        ctxs["right"].is_active = True
        controller = SimController(env.arms, cc)
        release_assists = ({s: ReleaseAssist(env, s, cc.get("release_assist", {}) or {}) for s in sides}
                           if self.task == "pick_cube" else {})
        self._geoms = geoms = {s: self._perceived_geometry(s, side_objs[s]) for s in sides}
        for s in sides:
            if geoms[s].get("bread"):
                controller.set_geometry(s, geoms[s]["bread"], env.T_cam_in_world)
        self._controller = controller
        self._mask_area0, self._rp_mask = {}, {}
        if controller.ga_reperceive != "off":
            m0 = self.perception.debug.get(sides[0], {}).get("masks")
            self._mask_area0 = {s: int(np.count_nonzero(self._side_mask(s, m0))) for s in sides}
        if tr is not None:
            tr["geoms"] = geoms
        start_delay = float(cc.get("bimanual_start_delay", 6.0))

        P = float(cc.get("policy_period", 0.3))
        Tc = 1.0 / float(cc.get("control_freq", 10.0))
        T_max = float(cc.get("max_episode_time", 40.0))
        deadline = T_max
        rec_dt = 1.0 / record_hz
        next_pol, next_ctl, next_rec = 0.0, 0.0, 0.0
        pending = None          # (deliver_time, payload) — inference latency
        frames, policy_log = list(intro_frames), []
        self._bread_max_z = {s: float(env.object_pos(self._manipulated_body(s))[2]) for s in sides}
        img_dir = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            if save_policy_images:
                img_dir = os.path.join(log_dir, "policy_view")
                os.makedirs(img_dir, exist_ok=True)
        n_pol = 0

        while env.t < deadline:
            t = env.t
            if tr is not None and t >= next_ctl - 1e-9:
                # state before the last physics step + the controls it ran with: replaying that one step
                # reproduces the state this tick (and a re-plan) sees, including the kinematics (site / body
                # poses), which mj_step leaves at the pre-step positions
                tr["pre"].append(dict(self._prev_state, ctrl=env.d.ctrl.astype(float).tolist())
                                 if getattr(self, "_prev_state", None) else None)
            # ---- real-time jobs never access MuJoCo or controller state ----
            if inference is not None:
                packet = inference.poll()
                if packet is not None:
                    requests, results, latency_wall = packet
                    step_log = {"t": next(iter(requests.values()))["t"], "applied_t": t,
                                "latency_wall": latency_wall, "sides": {}}
                    all_rt, all_g, grasp_windows = {}, {}, {}
                    for s, request in requests.items():
                        ctx = ctxs[s]
                        # A delayed prediction must not undo release/home sequencing.
                        if controller.muted[s] or ctx.wrap_phase is not None:
                            continue
                        full_grasp = results[s][0][self.policy.single_hand_side][2]
                        horizon = int(cc.get("exec_horizon", len(full_grasp)))
                        _, usable_grasp = remaining_plan(full_grasp[:horizon], full_grasp[:horizon],
                                                         t - request["t"], controller.control_freq,
                                                         controller.step_stride)
                        if not len(usable_grasp):
                            # Do not let an expired done/grasp prediction change state.
                            step_log["sides"][s] = {"traj_world": [], "grasp": [], "expired": True,
                                                    "done": float(results[s][1]),
                                                    "grasping": request["grasping"], "latched": request["latched"]}
                            continue
                        entry = {}
                        rt, g, vis, pW, dp = self._finish_side(ctx, request, results[s], policy_entry=entry)
                        n_steps = len(rt)
                        info = entry.get("chunk_grasp_assist")
                        logged_grasp = g if info is not None else full_grasp
                        rt, g = remaining_plan(rt, g, t - request["t"],
                                               controller.control_freq, controller.step_stride)
                        if rt:
                            all_rt[s], all_g[s] = rt, g
                            if info is not None:
                                skipped = n_steps - len(rt)
                                grasp_windows[s] = (info["close_idx"] - skipped, info["release_end"] - skipped)
                        entry.update(traj_world=np.round(pW, 4).tolist(),
                                     grasp=np.round(np.asarray(logged_grasp).ravel(), 3).tolist(),
                                     done=round(dp, 4), grasping=request["grasping"],
                                     latched=request["latched"], expired=not bool(rt))
                        if img_dir is not None:
                            fn = f"{n_pol:04d}_{s}.jpg"
                            cv2.imwrite(os.path.join(img_dir, fn), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
                            entry["image"] = fn
                        step_log["sides"][s] = entry
                    controller.update_target(all_rt, all_g, grasp_windows=grasp_windows)
                    policy_log.append(step_log)
                    n_pol += 1
                if t >= next_pol - 1e-9 and not inference.busy and t < T_max:
                    if len(sides) > 1 and t >= start_delay:
                        ctxs["left"].is_active = True
                    active = [s for s in ("right", "left") if s in ctxs
                              and ctxs[s].is_active and ctxs[s].wrap_phase is None and not ctxs[s].is_done]
                    if active:
                        clean = self.perception.clean_background()
                        inference.submit({s: self._prepare_side(ctxs[s], clean, t) for s in active})
                    next_pol = t + P
            # ---- synchronous evaluation keeps its original one-period delivery ----
            if inference is None and t >= next_pol - 1e-9:
                if pending is not None:
                    rt, grasp, grasp_windows = pending
                    active = {s: chunk for s, chunk in rt.items() if not controller.muted[s]}
                    controller.update_target(active, {s: grasp[s] for s in active}, grasp_windows=grasp_windows)
                    pending = None
                if not ctxs["right"].is_active:
                    ctxs["right"].is_active = True
                if len(sides) > 1 and not ctxs["left"].is_active and t >= start_delay:
                    ctxs["left"].is_active = True
                clean = self.perception.clean_background()
                all_rt, all_g, grasp_windows = {}, {}, {}
                step_log = {"t": t, "sides": {}}
                for s in ("right", "left"):
                    if s not in ctxs:
                        continue
                    ctx = ctxs[s]
                    if not ctx.is_active or ctx.wrap_phase is not None:
                        continue
                    entry = {}
                    rt, g, vis, pW, dp = self._run_side(ctx, clean, t, policy_entry=entry)
                    all_rt[s], all_g[s] = rt, g
                    info = entry.get("chunk_grasp_assist")
                    if info is not None:
                        grasp_windows[s] = (info["close_idx"], info["release_end"])
                    entry.update(traj_world=np.round(pW, 4).tolist(), grasp=np.round(np.asarray(g).ravel(), 3).tolist(),
                                 done=round(dp, 4), grasping=ctx.hand["is_grasping"],
                                 latched=ctx.hand["latched_obj"])
                    if img_dir is not None:
                        fn = f"{n_pol:04d}_{s}.jpg"
                        cv2.imwrite(os.path.join(img_dir, fn), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
                        entry["image"] = fn
                    step_log["sides"][s] = entry
                pending = (all_rt, all_g, grasp_windows)
                policy_log.append(step_log)
                n_pol += 1
                next_pol += P
            # ---- per-side wrap-up trigger ----
            for s, ctx in ctxs.items():
                if ctx.is_active and ctx.is_done and ctx.wrap_phase is None:
                    ctx.wrap_t0 = t
                    controller.muted[s] = True
                    controller.clear(s)
                    arm = env.arms[s]
                    arm.move_p(arm.get_p(), duration=0.05)      # halt
                    if ctx.withdrawal is not None:
                        deadline = max(deadline, t + 2 * ctx.withdrawal.timeout + 4)
                        if arm.gripper_cmd_closed():
                            self._prepare_release(ctx, controller, t)
                        else:
                            ctx.wrap_phase, ctx.wrap_t0 = "guard_open", t
                        continue
                    rel = cc.get("release", {}) or {}
                    if rel.get("place_down") and arm.gripper_cmd_closed() and geoms[s].get("place_z") is not None:
                        # lower the bread onto the plate before opening (instead of dropping it)
                        T = arm.T_base_in_world @ arm.get_T_ee_in_base()
                        z_goal = geoms[s]["place_z"] + float(rel.get("margin", 0.012))
                        if T[2, 3] > z_goal + 0.005:
                            T[2, 3] = z_goal
                            Tb = np.linalg.inv(arm.T_base_in_world) @ T
                            arm.move_p(T_to_p(Tb), duration=float(rel.get("place_time", 0.9)),
                                       safe_z_min=controller.safe_z_min)
                            ctx.wrap_phase = "place"
                    if ctx.wrap_phase is None and float(rel.get("settle", 0.0)) > 0:
                        ctx.wrap_phase = "settle"            # hold still a moment before opening
                    if ctx.wrap_phase is None:
                        ctx.wrap_phase = "open"
                        arm.open_gripper(goal_time=float(rel.get("open_time", 1.0)))
                    if verbose:
                        print(f"[sim] {s} done ({ctx.done_reason}) at t={t:.1f}s -> open + home")
            # ---- wrap-up sequencing (open -> home) ----
            for s, ctx in ctxs.items():
                if ctx.withdrawal is not None and self._advance_withdrawal(ctx, controller, t):
                    continue
                if ctx.wrap_phase in ("assist_open", "assist_settle"):
                    self._advance_assisted_release(ctx, release_assists[s], controller, t)
                    continue
                rel = cc.get("release", {}) or {}
                # Real wrap-up (AriaMimic inference/Inference.py, RobotArmTrossen.open_gripper(goal_time=1.0)):
                # two arms (_wrap_up_side) halt, open blocking, then go_home(3.0); one arm (run) opens
                # non-blocking, sleeps 0.5 s and starts go_home while the gripper is still opening.
                open_t = float(rel.get("open_time", 1.0))
                home_after = rel.get("home_after")
                home_after = float(home_after) if home_after is not None else (open_t if len(ctxs) > 1 else 0.5)
                if (ctx.wrap_phase == "place" and t - ctx.wrap_t0 >= float(rel.get("place_time", 0.9)) + 0.15
                        + float(rel.get("settle", 0.0))) or (ctx.wrap_phase == "settle" and t - ctx.wrap_t0 >= float(rel.get("settle", 0.0))):
                    ctx.wrap_phase = "open"
                    ctx.wrap_t0 = t
                    env.arms[s].open_gripper(goal_time=open_t)
                elif ctx.wrap_phase == "open" and t - ctx.wrap_t0 >= home_after:
                    ctx.wrap_t0 = t
                    d_back = float(rel.get("retreat", 0.0))
                    d_up = float(rel.get("lift", 0.0))
                    if d_up > 0 and d_back <= 0:
                        # lift the open hand straight up first: a bread pinned under a finger is
                        # freed instead of being dragged along by the move home
                        arm = env.arms[s]
                        T = arm.T_base_in_world @ arm.get_T_ee_in_base()
                        T[2, 3] += d_up
                        Tb = np.linalg.inv(arm.T_base_in_world) @ T
                        arm.move_p(T_to_p(Tb), duration=0.8, safe_z_min=controller.safe_z_min)
                        ctx.wrap_phase = "retreat"
                    elif d_back > 0:
                        # back the open fingers out along the approach before going home, so a bread
                        # resting on the plate is not dragged along
                        arm = env.arms[s]
                        T = arm.T_base_in_world @ arm.get_T_ee_in_base()
                        T[:3, 3] -= d_back * T[:3, 2]
                        T[2, 3] += float(rel.get("retreat_up", 0.02))
                        Tb = np.linalg.inv(arm.T_base_in_world) @ T
                        arm.move_p(T_to_p(Tb), duration=0.8, safe_z_min=controller.safe_z_min)
                        ctx.wrap_phase = "retreat"
                    else:
                        ctx.wrap_phase = "home"
                        env.arms[s].go_home(duration=3.0)
                elif ctx.wrap_phase == "retreat" and t - ctx.wrap_t0 >= 0.9:
                    ctx.wrap_phase = "home"
                    ctx.wrap_t0 = t
                    env.arms[s].go_home(duration=3.0)
                elif ctx.wrap_phase == "home" and t - ctx.wrap_t0 >= 3.1:
                    ctx.wrap_phase = "finished"
            # ---- controller ----
            if t >= next_ctl - 1e-9:
                for s, assist in release_assists.items():
                    ctx = ctxs[s]
                    if ctx.is_active and not ctx.is_done and ctx.wrap_phase is None and t < T_max:
                        if assist.update(t, controller.shared_grip[s] > controller.grasp_threshold):
                            self._start_assisted_release(ctx, controller, t)
                            # Only a release already triggered before the episode limit gets
                            # bounded extra time to open, settle, go home and record the tail.
                            deadline = max(deadline, t + controller.open_goal_time
                                           + 2 * assist.settle_timeout + 3.1 + 0.6 + Tc)
                            if ctx.withdrawal is not None:
                                deadline = max(deadline, t + 2 * ctx.withdrawal.timeout + 4)
                            if verbose:
                                print(f"[sim] {s} release assist at t={t:.1f}s -> open + settle + home")
                controller.tick()
                next_ctl += Tc
                for s in sides:
                    if controller.reperceive[s] is not None:
                        self._reperceive(s, ctxs[s], controller, geoms)
                if tr is not None:
                    tr["ticks"].append(self._trace_tick(controller, ctxs, t))
            if tr is not None:
                self._prev_state = self._phys_state()
            # ---- record ----
            if t >= next_rec - 1e-9:
                snap = env.snapshot()
                snap["grip_cmd"] = {s: float(env.arms[s].g_cmd) for s in sides}
                frames.append(snap)
                next_rec += rec_dt
            env.step()
            if inference is not None and env.viewer_update is None:
                inference.pace(env.dt)
            for s in sides:
                bz = env.object_pos(self._manipulated_body(s))[2]
                if bz > self._bread_max_z[s]:
                    self._bread_max_z[s] = float(bz)
            if all(c.wrap_phase in ("finished", "blocked") for c in ctxs.values()):
                # keep recording a short tail so the viewer can ease out
                tail_end = env.t + 0.6
                while env.t < tail_end:
                    if env.t >= next_rec - 1e-9:
                        snap = env.snapshot()
                        snap["grip_cmd"] = {s: float(env.arms[s].g_cmd) for s in sides}
                        frames.append(snap)
                        next_rec += rec_dt
                    env.step()
                    if inference is not None and env.viewer_update is None:
                        inference.pace(env.dt)
                break

        per_side = self.evaluate(ctxs)
        for s_ in per_side:
            if ctxs[s_].withdrawal is not None:
                per_side[s_]["placement_success"] = per_side[s_]["success"]
                per_side[s_]["withdrawal"] = ctxs[s_].withdrawal.report()
                per_side[s_]["success"] = bool(per_side[s_]["success"] and ctxs[s_].withdrawal.outcome == "finished")
            if s_ in release_assists:
                per_side[s_]["release_assist"] = release_assists[s_].report()
                if release_assists[s_].outcome == "open_timeout":
                    per_side[s_]["success"] = False
            if controller.events.get(s_):
                per_side[s_]["events"] = controller.events[s_][:24]
        success = all(v["success"] for v in per_side.values())
        res = EpisodeResult(success=success, per_side=per_side, duration=env.t, n_policy_steps=n_pol,
                            wall_time=time.time() - wall0, log_dir=log_dir,
                            metrics={"ik_fail": float(sum(controller.n_ik_fail.values())),
                                     "policy_inference_wall": self._policy_wall})
        if inference is not None:
            res.metrics["realtime"] = 1.0
            res.metrics["mean_policy_latency_wall"] = float(np.mean([p["latency_wall"] for p in policy_log])) if policy_log else 0.0
            # Poll latency includes time waiting for the runner to consume results.
            # Keep it separate from synchronous time spent inside infer().
            res.metrics.pop("policy_inference_wall")
            res.metrics["policy_observed_wall"] = float(sum(p["latency_wall"] for p in policy_log))
        if log_dir:
            self._save(log_dir, frames, policy_log, res, scene, side_objs)
        if verbose:
            print(f"[sim] episode: success={success} {json.dumps(per_side)} t={env.t:.1f}s "
                  f"policy_steps={n_pol} wall={res.wall_time:.1f}s")
        return res

    # ------------------------------------------------------------------
    def evaluate(self, ctxs: Dict[str, SideCtx]) -> Dict[str, dict]:
        """Success = the bread was released and rests on the plate: its centre is over the plate and
        no part of it touches the table (the plate's floor sits 8.5 mm above the table top)."""
        env = self.env
        if self.task == "pick_cube":
            return self._evaluate_pick_cube(ctxs)
        Tp = env.body_T_world("plate")
        R_plate = env.meta["objects"]["plate"]["R"]
        surface_z = env.meta.get("table_surface_z", 0.0)
        out = {}
        for s, ctx in ctxs.items():
            Tb = env.body_T_world(f"bread_{s}")
            dxy = float(np.linalg.norm(Tb[:2, 3] - Tp[:2, 3]))
            low = env.object_lowest_z(f"bread_{s}")
            on_plate = dxy < R_plate and low - surface_z > 0.003 and Tb[2, 3] - surface_z < 0.12
            released = not env.arms[s].gripper_cmd_closed()
            out[s] = {"success": bool(on_plate and released), "dist_to_plate_center": round(dxy, 4),
                      "on_plate": bool(on_plate), "released": bool(released),
                      "lowest_z": round(low, 4),
                      "success_strict": bool(dxy < R_plate - 0.02 and 0.004 < Tb[2, 3] - surface_z < 0.12 and released),
                      "bread_z": round(float(Tb[2, 3]), 4), "grasped": bool(ctx.hand["has_ever_grasped"]),
                      "bread_max_z": round(getattr(self, "_bread_max_z", {}).get(s, 0.0), 4),
                      "table_surface_z": float(surface_z),
                      "done_reason": ctx.done_reason or "timeout"}
        return out

    def _evaluate_pick_cube(self, ctxs: Dict[str, SideCtx]) -> Dict[str, dict]:
        env = self.env
        props = pick_cube_objects(self.cfg)
        container = props["container"]
        container_half = np.asarray(container["size"]) / 2
        world_in_container = np.linalg.inv(env.body_T_world("container"))
        wall = container["wall"]
        out = {}
        for side, ctx in ctxs.items():
            cube_name = self._manipulated_body(side)
            half = np.asarray(props[cube_name]["size"]) / 2
            corners = np.array([[x, y, z] for x in (-half[0], half[0])
                                for y in (-half[1], half[1]) for z in (-half[2], half[2])])
            relative = world_in_container @ env.body_T_world(cube_name)
            local = corners @ relative[:3, :3].T + relative[:3, 3]
            if container.get("kind") == "plate" or container.get("shape") == "rounded":
                from .container import contains_points
                inside = contains_points(local, container)
            else:
                inside = (np.all(np.abs(local[:, :2]) <= container_half[:2] - wall + 0.001)
                          and local[:, 2].min() >= -container_half[2] + wall - 0.003
                          and local[:, 2].max() <= container_half[2] + 0.003)
            da = env.obj_free_dadr[cube_name]
            speed = float(np.linalg.norm(env.d.qvel[da:da + 3]))
            settled = speed < 0.05 and np.linalg.norm(env.d.qvel[da + 3:da + 6]) < 0.5
            released = not env.arms[side].gripper_cmd_closed()
            grasped = bool(ctx.hand["has_ever_grasped"])
            out[side] = {"success": bool(inside and settled and released and grasped),
                         "inside_container": bool(inside), "released": released, "grasped": grasped,
                         "settled": bool(settled), "cube_speed": round(speed, 4),
                         "cube_z": round(float(env.object_pos(cube_name)[2]), 4),
                         "cube_max_z": round(getattr(self, "_bread_max_z", {}).get(side, 0.0), 4),
                         "dist_to_container_center": round(float(np.linalg.norm(relative[:2, 3])), 4),
                         "done_reason": ctx.done_reason or "timeout"}
        return out

    def _save(self, log_dir, frames, policy_log, res, scene, side_objs):
        env = self.env
        meta = dict(env.meta)
        meta["task"] = self.task
        meta["scene_only"] = False
        meta["execution_mode"] = self.cfg.get("execution_mode", "sync")
        meta["policy"] = dict(self.cfg["policy"])
        meta["seeds"] = dict(self._episode_seeds)
        meta["scene_init"] = env.default_scene()
        meta["scene_init"].update(scene or {})
        meta["result"] = {"success": res.success, "per_side": res.per_side, "duration": res.duration}
        meta["perception"] = {s: {k: {"T_obj_in_cam_static": np.round(v["T_obj_in_cam_static"], 5).tolist(),
                                      "kpts_local": np.round(v["kpts_local"], 5).tolist()}
                                  for k, v in so.objs_meta.items()} for s, so in side_objs.items()}
        with open(os.path.join(log_dir, "episode.json"), "w") as f:
            json.dump({"meta": meta, "frames": frames, "policy": policy_log}, f)
