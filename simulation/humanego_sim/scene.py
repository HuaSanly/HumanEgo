# -*- coding: utf-8 -*-
"""
MJCF scene builder for the HumanEgo serve_bread rig.

The geometry is driven by the *real* calibration: each arm's base pose comes
from `T_base_in_cam` (hand-eye calibration of the deployed robot) and the
camera is placed `cam_height` above the table. The generated XML is written
next to the assets with relative paths, so the very same file can be loaded by
MuJoCo's WebAssembly build in the browser.

Geom groups (used to render the policy's "clean" view without the robot):
    0  table / rig / floor          (visible in every view)
    1  robot visual meshes           (hidden in the policy view)
    2  object visual meshes          (visible in every view)
    3  collision geometry            (never rendered)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Collection, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from .cameras import CameraSpec
from .robots import ASSETS, RobotSpec
from .softbody import add_soft_bread

G_STATIC, G_ROBOT, G_OBJECT, G_COLLISION = 0, 1, 2, 3


def table_surface_z(cfg: dict) -> float:
    """Tabletop world height above the original surface; floor stays at -0.76 m."""
    table = cfg["rig"]["table"]
    height = float(table.get("height", 0.76))
    if not np.isfinite(height) or height <= float(table["thickness"]):
        raise ValueError("rig.table.height must be finite and exceed tabletop thickness")
    return height - 0.76


def _quat_wxyz(Rm: np.ndarray) -> List[float]:
    x, y, z, w = R.from_matrix(Rm).as_quat()
    return [float(w), float(x), float(y), float(z)]


def yaw_quat(yaw_deg: float) -> List[float]:
    return _quat_wxyz(R.from_euler("z", yaw_deg, degrees=True).as_matrix())


@dataclass
class RigGeometry:
    T_cam_in_world: np.ndarray                 # (4,4) OpenCV optical frame in world
    T_base_in_world: Dict[str, np.ndarray]     # per side
    T_base_in_cam: Dict[str, np.ndarray]


def rig_geometry(cfg: dict, sides: List[str], shared_body: bool = False) -> RigGeometry:
    """World poses of the camera and the arm bases from the real calibration.

    The arm bases are level (mounted on the table frame), so the world axes are
    the base axes; the camera pose follows from inv(T_base_in_cam)."""
    rig = cfg["rig"]
    calibration = rig["T_base_in_cam"]
    Tbc = {s: np.array(calibration["right" if shared_body else s], dtype=np.float64)
           for s in ("right", "left")}
    T_cam_in_base = np.linalg.inv(Tbc["right"])            # camera in the right base frame
    # place the right base so that the camera ends up at (0, 0, cam_height)
    p_base_r = np.array([0.0, 0.0, rig["cam_height"]]) - T_cam_in_base[:3, 3]
    T_base_r = np.eye(4)
    T_base_r[:3, 3] = p_base_r
    T_cam = T_base_r @ T_cam_in_base
    T_base = {}
    for s in ("right", "left"):
        T_base[s] = T_cam @ Tbc[s]
    view = rig.get("camera_pose")
    if view:
        # Change the observation camera without moving the calibrated robot bases.
        pitch = np.deg2rad(float(view["pitch_deg"]))
        T_cam = np.eye(4)
        T_cam[:3, :3] = [[0, -np.sin(pitch), np.cos(pitch)], [-1, 0, 0],
                            [0, -np.cos(pitch), -np.sin(pitch)]]
        T_cam[:3, 3] = view["position"]
        Tbc = {s: np.linalg.inv(T_cam) @ T_base[s] for s in T_base}
    if base_pose := rig.get("base_pose"):
        # Floor-mounted robots have an explicit world pose, independent of the
        # camera calibration used by the original table-mounted arms.
        pose_sides = list(dict.fromkeys(["right", *sides])) if shared_body else sides
        for side in pose_sides:
            pose = base_pose.get(side)
            if pose is None and shared_body and side == "left":
                continue                   # use the same base as the right arm
            if pose is None:
                pose = base_pose.get("robot")
            if pose is None:
                raise ValueError(f"rig.base_pose is missing {side}")
            position = np.asarray(pose.get("position"), dtype=float)
            angles = np.asarray(pose.get("rpy_deg", [0, 0, 0]), dtype=float)
            if position.shape != (3,) or angles.shape != (3,) or not np.isfinite(np.r_[position, angles]).all():
                raise ValueError(f"rig.base_pose.{side} requires finite position and rpy_deg triples")
            T_base[side] = np.eye(4)
            T_base[side][:3, :3] = R.from_euler("xyz", angles, degrees=True).as_matrix()
            T_base[side][:3, 3] = position
            Tbc[side] = np.linalg.inv(T_cam) @ T_base[side]
            if shared_body and side == "left" and not np.allclose(T_base["left"], T_base["right"]):
                raise ValueError("rig.base_pose.left must match the shared robot base pose")
    if shared_body:
        T_base["left"] = T_base["right"]
        Tbc["left"] = Tbc["right"]
    return RigGeometry(T_cam_in_world=T_cam, T_base_in_world={s: T_base[s] for s in sides},
                       T_base_in_cam={s: Tbc[s] for s in sides})


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _rel(path_from_assets: str) -> str:
    return path_from_assets.replace(os.sep, "/")


def _spec_with_rel_paths(xml_rel: str) -> mujoco.MjSpec:
    """Load an MJCF and rewrite its asset paths relative to the assets root."""
    xml_path = os.path.join(ASSETS, xml_rel)
    child = mujoco.MjSpec.from_file(xml_path)
    rel_dir = os.path.relpath(os.path.dirname(xml_path), ASSETS)
    mdir = child.meshdir or ""
    tdir = child.texturedir or ""
    for m in child.meshes:
        if m.file:
            m.file = _rel(os.path.normpath(os.path.join(rel_dir, mdir, m.file)))
    for t in child.textures:
        if t.file:
            t.file = _rel(os.path.normpath(os.path.join(rel_dir, tdir, t.file)))
    child.meshdir = ""
    child.texturedir = ""
    child.modelfiledir = ASSETS
    return child


def _load_robot_spec(robot: RobotSpec, phys: dict, head_pose: Optional[dict] = None) -> mujoco.MjSpec:
    child = _spec_with_rel_paths(robot.xml)
    arms = robot.arms_in_model()
    if head_pose:
        if robot.name != "brx20260825":
            raise ValueError("rig.head_pose currently supports brx20260825")
        with open(os.path.join(ASSETS, os.path.dirname(robot.xml), "provenance.json")) as file:
            parked = json.load(file)["parked_joints"]
        # The importer folds these -Z joint rotations into fixed body frames.
        # Apply a scene-local delta from the recorded import pose.
        for field, joint, body in (("pan_deg", "Head02_Joint", "Head02_Link"),
                                    ("tilt_deg", "Head03_Joint", "Head03_Link")):
            if field in head_pose:
                angle = np.deg2rad(float(head_pose[field]))
                if not np.isfinite(angle):
                    raise ValueError("rig.head_pose angles must be finite")
                node = child.body(body)
                rotation = R.from_quat(np.asarray(node.quat)[[1, 2, 3, 0]])
                node.quat = (rotation * R.from_euler("z", parked[joint] - angle)).as_quat()[[3, 0, 1, 2]]
    for att in robot.attach:                     # e.g. Robotiq 2F-85 on the UR5e flange
        sub = _spec_with_rel_paths(att["xml"])
        child.attach(sub, prefix=att.get("prefix", ""), site=child.site(att["site"]))
    if robot.tool_site_spec:
        ts = child.body(robot.tool_site_spec["body"]).add_site()
        ts.name = robot.tool_site
        ts.pos = list(robot.tool_site_spec["pos"])
        ts.size = [0.004, 0, 0]
        ts.group = 5
    # one visual / collision convention for every robot: visuals in group 1 (hidden in the
    # policy's clean view), collision in group 3
    for g in child.geoms:
        if g.contype == 0 and g.conaffinity == 0:
            g.group = G_ROBOT
        else:
            g.group = G_COLLISION
    # finger pads (silicone / rubber on all three hands): physics.pad_friction for every collision geom of
    # the finger bodies, at priority 0 so that a bread contact takes the larger friction of the two
    if phys.get("pad_friction") is not None:
        for fb in (body for arm in arms for body in arm.finger_bodies):
            for g in child.body(fb).find_all(mujoco.mjtObj.mjOBJ_GEOM):
                if g.contype or g.conaffinity:
                    g.friction = [float(phys["pad_friction"]), g.friction[1], g.friction[2]]
                    g.priority = 0
    # real servos run on-board gravity compensation
    for b in child.bodies:
        if b.name != "world":
            b.gravcomp = 1.0
    # stiffer position servos (the real driver tracks within ~1 mm); keep the
    # Menagerie ratios between joints
    kp_scale = float(robot.kp_scale if robot.kp_scale is not None else phys.get("arm_kp_scale", 1.0))
    kv_ratio = float(phys.get("arm_kv_ratio", 0.0))
    arm_set = {actuator for arm in arms for actuator in arm.arm_actuators}
    grippers = {arm.gripper_actuator: arm for arm in arms}
    overrides = phys.get("robot_gripper", {})
    tune_gains = robot.kp_scale is None          # only the WidowX AI servos are re-tuned
    for a in child.actuators:
        if a.name in arm_set and tune_gains:
            kp = a.gainprm[0] * kp_scale
            a.gainprm[0] = kp
            a.biasprm[1] = -kp
            a.biasprm[2] = -kv_ratio * kp
            a.forcerange = [a.forcerange[0] * 2.0, a.forcerange[1] * 2.0]
        elif a.name in grippers:
            arm = grippers[a.name]
            if not arm.gripper_force_param and robot.name not in overrides:
                continue
            # physics.gripper_force / gripper_kp_scale tune the Trossen (real rig); other robots use their
            # RobotSpec values unless physics.robot_gripper.<robot> overrides them
            rg = overrides.get(robot.name, {})
            trossen = robot.name == "trossen_wxai"
            f = float(phys.get("gripper_force", arm.gripper_force) if trossen else rg.get("force", arm.gripper_force))
            a.forcerange = [-f, f]
            a.forcelimited = 1
            gk = float(phys.get("gripper_kp_scale", 1.0) if trossen else rg.get("kp_scale", arm.gripper_kp_scale))
            if gk != 1.0:              # servo stiffness: how hard a closed-on-bread gripper squeezes
                a.gainprm[0] *= gk
                a.biasprm[1] *= gk
                a.biasprm[2] *= float(np.sqrt(gk))
    return child


def _add_box(body, name, size, pos, rgba=None, material=None, group=G_STATIC, collide=True, quat=None):
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = list(size)
    g.pos = list(pos)
    if quat is not None:
        g.quat = list(quat)
    if rgba is not None:
        g.rgba = list(rgba)
    if material is not None:
        g.material = material
    g.group = group
    if not collide:
        g.contype = 0
        g.conaffinity = 0
    return g


# ---------------------------------------------------------------------------
# main builder
# ---------------------------------------------------------------------------
def build_scene(cfg: dict, robot: RobotSpec, cam: CameraSpec, out_name: Optional[str] = None) -> Tuple[str, dict]:
    """Build the MJCF, write it under ASSETS/scenes/, and return (xml_path, meta)."""
    task = cfg.get("task", "serve_bread")
    pick_cube = task == "pick_cube"
    mode = cfg.get("mode", "single" if pick_cube else "bimanual")
    if mode not in robot.supported_modes:
        raise ValueError(f"{robot.label} supports modes {robot.supported_modes}, got {mode!r}")
    sides = ["right", "left"] if mode == "bimanual" else ["right"]
    mounts = ["right"] if robot.shared_body else sides
    pick_objects = pick_cube_objects(cfg, mode) if pick_cube else {}
    phys = cfg.get("physics", {})
    geo = rig_geometry(cfg, sides, shared_body=robot.shared_body)

    spec = mujoco.MjSpec()
    spec.modelname = f"humanego_{task}_{robot.name}_{mode}"
    spec.modelfiledir = ASSETS          # relative asset paths resolve from the assets root
    spec.compiler.degree = False
    spec.compiler.autolimits = True
    soft = not pick_cube and phys.get("bread_model", "soft") == "soft"
    spec.option.timestep = float(phys.get("timestep", 0.002))
    # flex elasticity is only integrated implicitly by the `discrete` (velocity-stepping) integrator
    spec.option.integrator = (mujoco.mjtIntegrator.mjINT_DISCRETE if soft
                              else mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    # high impratio = stiff friction relative to the normal direction: no slow creep of a held bread
    spec.option.impratio = float(phys.get("impratio", 100.0 if soft else 10.0))
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1440
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.22, 0.22, 0.22]
    spec.visual.headlight.diffuse = [0.22, 0.22, 0.22]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.stat.center = [0.45, 0.0, 0.1]
    spec.stat.extent = 1.0

    # ---------------- assets ----------------
    tex = spec.add_texture()
    tex.name = "skybox"
    tex.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    tex.rgb1 = [0.80, 0.80, 0.78]
    tex.rgb2 = [0.55, 0.55, 0.53]
    tex.width, tex.height = 512, 3072

    t = spec.add_texture()
    t.name = "maple"
    t.type = mujoco.mjtTexture.mjTEXTURE_2D
    t.file = "objects/table/maple.png"
    m = spec.add_material()
    m.name = "maple"
    m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "maple"
    m.texrepeat = [2.0, 2.0]
    m.texuniform = True
    m.specular = 0.15
    m.shininess = 0.3

    appearance = cfg.get("appearance", {})
    table_look = appearance.get("table", {})
    if table_look:
        m = spec.add_material()
        m.name = "table_custom"
        m.rgba = table_look["rgba"]
        m.specular = float(table_look.get("specular", 0.05))
        m.shininess = float(table_look.get("shininess", 0.1))

    m = spec.add_material()
    m.name = "frame_black"
    m.rgba = [0.06, 0.06, 0.065, 1.0]
    m.specular = 0.3
    m.shininess = 0.5

    m = spec.add_material()
    m.name = "floor"
    m.rgba = [0.62, 0.62, 0.60, 1.0]
    m.reflectance = 0.0

    breads = {} if pick_cube else _breads(cfg, mode, sides)
    kinds = sorted({b["type"] for b in breads.values()})
    bread_vis = {}
    for obj in kinds:
        t = spec.add_texture()
        t.name = f"{obj}_tex"
        t.type = mujoco.mjtTexture.mjTEXTURE_2D
        t.file = f"objects/{obj}/{obj}.png"
        mm = spec.add_material()
        mm.name = f"{obj}_mat"
        mm.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{obj}_tex"
        mm.specular = 0.35             # glossy egg wash
        mm.shininess = 0.45
        d = os.path.join(ASSETS, "objects", obj)
        if soft:
            import trimesh
            surf = phys.get("soft", {}).get("surface", "coarse")
            fm = trimesh.load(os.path.join(d, f"{obj}_flex{'_fine' if surf == 'fine' else ''}.obj"),
                              force="mesh", process=False)
            z = np.load(os.path.join(d, f"{obj}_vis.npz"))
            rad = float(phys.get("soft", {}).get("radius", 0.001))
            # one flex mesh per distinct size of this kind (scene.bread.<side>.scale)
            for sc in sorted({_bread_scale(b) for b in breads.values() if b["type"] == obj}):
                me = spec.add_mesh()
                me.name = _scaled(f"{obj}_flex", sc)
                # the flex surface carries a contact shell of `radius`: shrink it by that much so the
                # outer contact surface stays on the visible crust (a thick shell resists tunnelling)
                Vf = np.asarray(fm.vertices) * sc
                ext_f = Vf.max(0) - Vf.min(0)
                Vf = Vf * np.maximum(ext_f - 2 * rad, 1e-3) / ext_f
                me.uservert = Vf.ravel().tolist()
                me.userface = np.asarray(fm.faces).ravel().tolist()
                bread_vis[(obj, sc)] = (z["V"] * sc, z["F"], z["UV"])
        else:
            n_col = len([f for f in os.listdir(d) if f.startswith(f"{obj}_col")])
            for sc in sorted({_bread_scale(b) for b in breads.values() if b["type"] == obj}):
                for mn, fn in [(f"{obj}_vis", f"{obj}.obj")] + [(f"{obj}_col{i}", f"{obj}_col{i}.obj") for i in range(n_col)]:
                    mc = spec.add_mesh()
                    mc.name = _scaled(mn, sc)
                    mc.file = f"objects/{obj}/{fn}"
                    if sc != 1.0:
                        mc.scale = [sc, sc, sc]

    if not pick_cube:
        pm = _plate_metadata()
        _add_plate_assets(spec, pm)

    wb = spec.worldbody

    # ---------------- lights ----------------
    l = wb.add_light()
    l.name = "key"
    l.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    l.pos = [-0.6, 0.8, 2.5]
    l.dir = list(-np.array([-0.6, 0.8, 2.5]) / np.linalg.norm([-0.6, 0.8, 2.5]))
    l.diffuse = [0.48, 0.48, 0.48]
    l.specular = [0.15, 0.15, 0.15]
    l.castshadow = True
    l2 = wb.add_light()
    l2.name = "fill"
    l2.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    l2.pos = [1.5, -1.0, 2.0]
    l2.dir = list(-np.array([1.5, -1.0, 2.0]) / np.linalg.norm([1.5, -1.0, 2.0]))
    l2.diffuse = [0.16, 0.16, 0.16]
    l2.castshadow = False
    lighting = appearance.get("lighting", {})
    if lighting:
        spec.visual.headlight.ambient = lighting["ambient"]
        spec.visual.headlight.diffuse = [0, 0, 0]
        l.diffuse = lighting["key"]
        l.dir = lighting["direction"]
        l2.diffuse = lighting["fill"]

    # ---------------- floor + table ----------------
    tb = cfg["rig"]["table"]
    th = float(tb["thickness"])
    surface_z = table_surface_z(cfg)
    table_h = 0.76 + surface_z
    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [4.0, 4.0, 0.05]
    floor.pos = [0.4, 0.0, -0.76]
    floor.material = "floor"
    floor.group = G_STATIC

    table = wb.add_body()
    table.name = "table"
    table.pos = [0, 0, surface_z]
    cx = 0.5 * (tb["x_min"] + tb["x_max"])
    sx = 0.5 * (tb["x_max"] - tb["x_min"])
    sy = float(tb["half_width"])
    gtop = _add_box(table, "table_top", [sx, sy, th / 2], [cx, 0.0, -th / 2],
                    material="table_custom" if table_look else "maple")
    gtop.friction = [float(phys.get("table_friction", 0.8)), 0.005, 0.0001]
    leg_h = (table_h - th) / 2
    for i, (lx, ly) in enumerate([(tb["x_min"] + 0.06, sy - 0.06), (tb["x_min"] + 0.06, -sy + 0.06),
                                  (tb["x_max"] - 0.06, sy - 0.06), (tb["x_max"] - 0.06, -sy + 0.06)]):
        _add_box(table, f"table_leg{i}", [0.025, 0.025, leg_h], [lx, ly, -th - leg_h],
                 material="frame_black", collide=False)
    for i, marker in enumerate(appearance.get("markers", [])):
        for axis in (0, 1):
            size = [0.002, 0.014, 0.00015] if axis == 0 else [0.014, 0.002, 0.00015]
            _add_box(table, f"marker_{i}_{axis}", size, [*marker, 0.0002],
                     rgba=[0.025, 0.025, 0.025, 1], collide=False)
    if appearance.get("wall"):
        wall = appearance["wall"]
        _add_box(wb, "background_wall", [0.015, 2, 1], [wall["x"], 0, 0.8],
                 rgba=wall["rgba"], collide=False)

    # ---------------- rig frame (visual): rail behind the camera's view frustum, brackets to the
    # arm bases, and the camera mast. Nothing of it is visible from the policy camera.
    rig = wb.add_body()
    rig.name = "rig_frame"
    base_z = float(geo.T_base_in_world["right"][2, 3])
    base_x = float(geo.T_base_in_world["right"][0, 3])
    cam_p = geo.T_cam_in_world[:3, 3]
    if cfg["rig"].get("arm_mount", True):
        rail_x = cam_p[0] + 0.02
        rail_y = max(max(abs(geo.T_base_in_world[s][1, 3]) for s in mounts) + 0.10, 0.42)
        rail_z = base_z - 0.035
        _add_box(rig, "rail", [0.02, rail_y, 0.02], [rail_x, 0.0, rail_z], material="frame_black")
        for s in mounts:
            by = float(geo.T_base_in_world[s][1, 3])
            _add_box(rig, f"bracket_{s}", [(base_x - rail_x) / 2 + 0.03, 0.045, 0.006],
                     [(base_x + rail_x) / 2, by, base_z - 0.006], material="frame_black")
        for i, yy in enumerate((rail_y - 0.02, -rail_y + 0.02)):
            _add_box(rig, f"post{i}", [0.02, 0.02, (rail_z - 0.02) / 2], [rail_x, yy, (rail_z - 0.02) / 2],
                     material="frame_black")
    mast_h = cam_p[2] - surface_z + 0.05
    _add_box(rig, "mast", [0.015, 0.015, mast_h / 2], [cam_p[0] - 0.045, 0.0, surface_z + mast_h / 2], material="frame_black")
    _add_box(rig, "cam_arm", [0.03, 0.012, 0.01], [cam_p[0] - 0.02, 0.0, cam_p[2] + 0.03], material="frame_black")
    # camera body (D405-sized housing) aligned with the optical axis
    R_cam = geo.T_cam_in_world[:3, :3]
    _add_box(rig, "camera_housing", [0.021, 0.0115, 0.021], cam_p - R_cam[:, 2] * 0.012,
             rgba=[0.12, 0.12, 0.13, 1], quat=_quat_wxyz(R_cam @ np.diag([1, 1, 1])), collide=False)

    # ---------------- policy camera (OpenCV -> MuJoCo: flip y and z) ----------------
    c = wb.add_camera()
    c.name = "policy_cam"
    c.pos = list(cam_p)
    c.quat = _quat_wxyz(R_cam @ np.diag([1.0, -1.0, -1.0]))
    c.fovy = cam.fovy_deg
    if cfg.get("camera_intrinsics"):
        c.resolution = [cam.width, cam.height]
        c.sensor_size = [cam.width / 1000, cam.height / 1000]
        c.focal_pixel = [cam.fx, cam.fy]
        c.principal_pixel = [cam.cx - cam.width / 2, cam.height / 2 - cam.cy]

    # a few nice viewing cameras for videos
    # Face the arm straight across the table, inside pick-cube's background wall.
    front = ([0.28, 1.00, 0.65], [0.28, -0.20, 0.16]) if pick_cube else ([1.45, -0.55, 0.62], [0.42, 0.0, 0.05])
    side = ([0.85, 0.85, 1.10], [0.34, -0.02, 0.08]) if pick_cube else ([0.55, -1.25, 0.55], [0.45, 0.0, 0.05])
    for name, pos, look in [("front_view", *front),
                            ("side_view", *side),
                            ("top_view", [0.50, 0.0, 1.35], [0.45, 0.0, 0.0])]:
        view = cfg["rig"].get("view_cameras", {}).get(name, {})
        pos, look = view.get("position", pos), view.get("look_at", look)
        cc = wb.add_camera()
        cc.name = name
        pos = np.array(pos)
        fwd = np.array(look) - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1.0])
        if np.linalg.norm(right) < 1e-6:
            right = np.array([0, -1.0, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        cc.pos = list(pos)
        cc.quat = _quat_wxyz(np.stack([right, up, -fwd], 1))
        cc.fovy = float(view.get("fovy", 40.0))

    # ---------------- arms ----------------
    for s in mounts:
        child = _load_robot_spec(robot, phys, cfg["rig"].get("head_pose"))
        child.option.impratio = spec.option.impratio      # the parent's options win; avoid the attach warning
        child.option.integrator = spec.option.integrator
        Tb = geo.T_base_in_world[s].copy()
        Tb[:3, 3] += np.array(robot.mount_offset)
        fr = wb.add_frame()
        fr.pos = list(Tb[:3, 3])
        fr.quat = _quat_wxyz(Tb[:3, :3])
        spec.attach(child, prefix=f"{s}/", frame=fr)
        # soft-bread proxy: real bread deforms around the fingers and gives a form-closure
        # grip even when pinched near its top. Rigid sim bread cannot, so each finger gets an
        # adhesion actuator that the driver switches on only while the gripper is closed.
        gain = 0.0 if soft or pick_cube else float(phys.get("finger_adhesion", 0.0))
        if gain > 0:
            for fb in (body for arm in robot.arms_in_model() for body in arm.finger_bodies):
                act = spec.add_actuator()
                act.name = f"{s}/adhesion_{fb}"
                act.trntype = mujoco.mjtTrn.mjTRN_BODY
                act.target = f"{s}/{fb}"
                act.set_to_adhesion(gain)
                act.ctrlrange = [0.0, 1.0]

    # ---------------- objects ----------------
    sc = cfg["scene"]
    breads = {} if pick_cube else _breads(cfg, mode, sides)
    plate_pose = None if pick_cube else (sc["single"]["plate"] if mode == "single" else sc["plate"])

    bm = phys.get("bread_mass", {})
    bf = phys.get("bread_friction", [1.0, 0.01, 0.0005])
    contact = {"friction": list(bf), "condim": int(phys.get("bread_condim", 4)),
               "solref": list(phys.get("bread_solref", [0.004, 1.0])),
               "solimp": list(phys.get("bread_solimp", [0.9, 0.95, 0.001, 0.5, 2.0])),
               "priority": int(phys.get("bread_priority", 1)), "solmix": float(phys.get("bread_solmix", 1.0))}
    obj_meta = _add_pick_cube(spec, wb, pick_objects, surface_z)
    for s, bd in breads.items():
        kind = bd["type"]
        x, y, yaw = bd["pose"]
        scl = _bread_scale(bd)                   # uniform size variation, same density
        ext = _mesh_extents(kind) * scl
        mass = float(bm.get(kind, 0.055)) * scl ** 3
        if soft:
            sp_cfg = dict(phys.get("soft", {}))
            cells = sp_cfg.get("cells", {})
            sp_cfg["cells"] = cells.get(kind, [4, 2, 2]) if isinstance(cells, dict) else cells
            # compiled undeformed with yaw 0; the episode reset places it (env.set_object_pose)
            grid = add_soft_bread(spec, f"bread_{s}", kind, [x, y, surface_z + ext[2] / 2 + 0.0008], mass,
                                  bread_vis[(kind, scl)], _scaled(f"{kind}_flex", scl), f"{kind}_mat", sp_cfg, contact,
                                  flex_group=G_COLLISION, skin_group=G_OBJECT)
            obj_meta[f"bread_{s}"] = {"kind": kind, "extents": ext.tolist(), "side": s, "soft": grid}
            if scl != 1.0:
                obj_meta[f"bread_{s}"]["scale"] = scl
            continue
        b = wb.add_body()
        b.name = f"bread_{s}"
        b.pos = [x, y, surface_z + ext[2] / 2 + 0.0005]
        b.quat = yaw_quat(yaw)
        fj = b.add_freejoint()
        fj.name = f"bread_{s}_free"
        g = b.add_geom()
        g.name = f"bread_{s}_vis"
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = _scaled(f"{kind}_vis", scl)
        g.material = f"{kind}_mat"
        g.group = G_OBJECT
        g.contype = 0
        g.conaffinity = 0
        g.density = 0
        d = os.path.join(ASSETS, "objects", kind)
        n_col = len([f for f in os.listdir(d) if f.startswith(f"{kind}_col")])
        # MuJoCo derives mass from geom volume x density: pick the density that gives the real weight
        import trimesh
        vol = sum(trimesh.load(os.path.join(d, f"{kind}_col{i}.obj"), force="mesh").convex_hull.volume
                  for i in range(n_col)) * scl ** 3
        dens = mass / max(vol, 1e-9)
        for i in range(n_col):
            gc = b.add_geom()
            gc.name = f"bread_{s}_col{i}"
            gc.type = mujoco.mjtGeom.mjGEOM_MESH
            gc.meshname = _scaled(f"{kind}_col{i}", scl)
            gc.group = G_COLLISION
            gc.friction = contact["friction"]
            gc.solref = contact["solref"]
            gc.solimp = contact["solimp"]
            gc.priority = 1          # bread's (soft) contact parameters win against the finger pads
            gc.condim = contact["condim"]
            gc.rgba = [0.8, 0.5, 0.2, 0.0]
            gc.density = dens
        obj_meta[f"bread_{s}"] = {"kind": kind, "extents": ext.tolist(), "side": s}
        if scl != 1.0:
            obj_meta[f"bread_{s}"]["scale"] = scl

    if not pick_cube:
        # plate: visual lathe mesh + primitive collision (flat well + tilted rim ring)
        px, py, pyaw = plate_pose
        pb = wb.add_body()
        pb.name = "plate"
        pb.pos = [px, py, surface_z + 0.0005]
        pb.quat = yaw_quat(pyaw)
        fj = pb.add_freejoint()
        fj.name = "plate_free"
        friction = ([float(phys["plate_friction"]), 0.005, 0.0001]
                    if "plate_friction" in phys else None)
        _add_plate_geoms(pb, pm, float(phys.get("plate_mass", 0.45)), friction)
        obj_meta["plate"] = {"kind": "plate", "R": pm["R"], "H": pm["H"]}

    # ---------------- write ----------------
    os.makedirs(os.path.join(ASSETS, "scenes"), exist_ok=True)
    model = spec.compile()                        # validate before writing
    xml = spec.to_xml()
    if out_name is None:
        import hashlib
        h = hashlib.sha1(xml.encode()).hexdigest()[:10]
        out_name = f"{task}_{robot.name}_{mode}_{h}.xml"
    xml_path = os.path.join(ASSETS, out_name)   # sits at the assets root -> relative asset paths
    if not os.path.exists(xml_path):
        tmp = f"{xml_path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(xml)
        os.replace(tmp, xml_path)                 # atomic: parallel workers never see a partial file
    meta = {
        "sides": sides,
        "shared_body": robot.shared_body,
        "mode": mode,
        "robot": robot.name,
        "camera": cam.name,
        "T_cam_in_world": geo.T_cam_in_world.tolist(),
        "T_base_in_world": {s: geo.T_base_in_world[s].tolist() for s in sides},
        "T_base_in_cam": {s: geo.T_base_in_cam[s].tolist() for s in sides},
        "objects": obj_meta,
        "K": cam.K.tolist(),
        "image_size": [cam.height, cam.width],
        "nq": int(model.nq),
        "table_surface_z": surface_z,
    }
    if pick_cube:
        meta["object_roles"] = {role: [n for n, obj in pick_objects.items() if obj["role"] == role]
                                for role in ("obj1", "obj2")}
    return xml_path, meta


def pick_cube_objects(cfg: dict, mode: Optional[str] = None) -> dict:
    """Resolve the shared container and the active cubes for a pick_cube scene.

    Mode-specific definitions may override common objects. New side cubes
    inherit the common cube's geometry when it is supplied as a template.
    """
    mode = mode or cfg.get("mode", "single")
    scene = cfg["scene"]
    common = scene.get("objects", {})
    overrides = scene.get(mode, {}).get("objects", {})
    cube_template = {k: v for k, v in common.get("cube", {}).items() if k != "side"}
    objects = {name: {**common.get(name, cube_template if name.startswith("cube_") else {}),
                      **overrides.get(name, {})}
               for name in dict.fromkeys([*overrides, *common])}
    if "container" not in objects:
        raise ValueError("pick_cube requires a shared container")
    active = {"container": objects["container"]}
    plate = active["container"]
    if plate.get("kind") == "plate":
        for key, value in _plate_metadata().items():
            plate.setdefault(key, value)
        scale = float(plate.setdefault("scale", 1.0))
        diameter = 2 * plate["R"] * scale
        plate.setdefault("size", [diameter, diameter, plate["H"] * scale])
        plate.setdefault("wall", (plate["foot_h"] + plate["t"]) * scale)
        plate.setdefault("mass", 0.45)
        plate.setdefault("friction", [0.4, 0.01, 0.001])
    for side in ("right", "left") if mode == "bimanual" else ("right",):
        key = f"cube_{side}"
        for name, obj in objects.items():
            default_side = side if name == key or (mode == "single" and name == "cube") else None
            if (name in ("cube", key) or obj.get("kind") == "cube") and obj.get("side", default_side) == side:
                active["cube" if mode == "single" and name == "cube" else key] = obj
                break
        else:
            raise ValueError(f"pick_cube {mode} requires a cube for the {side} arm")
    return active


def pick_cube_name(side: str, object_names: Collection[str]) -> str:
    name = f"cube_{side}"
    return name if name in object_names else "cube"


def _plate_metadata() -> dict:
    with open(os.path.join(ASSETS, "objects", "plate", "plate_meta.json"), encoding="utf-8") as file:
        return json.load(file)


def _add_plate_assets(spec, plate: dict) -> None:
    mesh = spec.add_mesh()
    mesh.name = "plate_vis"
    mesh.file = "objects/plate/plate.obj"
    scale = float(plate.get("scale", 1.0))
    if scale != 1.0:
        mesh.scale = [scale] * 3
    material = spec.add_material()
    material.name = "plate_mat"
    material.rgba = plate["rgba"]
    material.specular = float(plate.get("specular", 0.25))
    material.shininess = float(plate.get("shininess", 0.35))


def _add_plate_geoms(body, plate: dict, mass: float, friction, z_offset: float = 0.0) -> None:
    scale = float(plate.get("scale", 1.0))
    radius, height, well, thickness, foot = (plate[key] * scale for key in ("R", "H", "r_well", "t", "foot_h"))
    visual = body.add_geom()
    visual.name = "plate_vis"
    visual.type = mujoco.mjtGeom.mjGEOM_MESH
    visual.meshname = "plate_vis"
    visual.material = "plate_mat"
    visual.pos = [0, 0, z_offset]
    visual.group = G_OBJECT
    visual.contype = visual.conaffinity = 0
    visual.density = 0
    if z_offset:
        visual.mass = 0
    floor = foot + thickness
    well_contact_radius = well + 0.004 * scale
    well_geom = body.add_geom()
    well_geom.name = "plate_well"
    well_geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    well_geom.size = [well_contact_radius, floor / 2, 0]
    well_geom.pos = [0, 0, floor / 2 + z_offset]
    contacts = [well_geom]
    segments = 28
    slope = np.arctan2(height - floor, radius - well)
    length = np.hypot(radius - well, height - floor)
    radius_mid = 0.5 * (radius + well)
    half_width = np.pi * radius_mid / segments + 0.002 * scale
    half_thickness = 0.0025 * scale
    rim_z = 0.5 * (floor + height) - half_thickness + z_offset
    # Tilt about each segment's radial frame in pick_cube. Preserve serve_bread contacts.
    axes = "ZY" if z_offset else "zy"
    for i in range(segments):
        angle = 2 * np.pi * i / segments
        rotation = R.from_euler(axes, [angle, -slope]).as_matrix()
        contacts.append(_add_box(body, f"plate_rim{i}", [length / 2, half_width, half_thickness],
                                 [radius_mid * np.cos(angle), radius_mid * np.sin(angle), rim_z],
                                 quat=_quat_wxyz(rotation)))
    volume = np.pi * well_contact_radius ** 2 * floor + segments * (length * 2 * half_width * (2 * half_thickness))
    for geom in contacts:
        geom.group = G_COLLISION
        geom.rgba = [0, 0, 1, 0]
        geom.density = mass / volume
        if friction is not None:
            geom.friction = friction


def _add_pick_cube(spec, worldbody, objects: dict, surface_z: float = 0.0) -> dict:
    meta = {}
    for name, obj in objects.items():
        size = np.asarray(obj["size"], dtype=float)
        if size.shape != (3,) or np.any(size <= 0):
            raise ValueError(f"scene.objects.{name}.size must contain three positive lengths")
        half = size / 2
        x, y, yaw = obj["pose"]
        body = worldbody.add_body()
        body.name = name
        body.pos = [x, y, surface_z + half[2] + 0.0008]
        body.quat = yaw_quat(yaw)
        body.add_freejoint().name = f"{name}_free"
        if obj["kind"] == "plate":
            scale = float(obj["scale"])
            _add_plate_assets(spec, obj)
            # The shared mesh has a bottom origin, while pick_cube uses the vertical center.
            _add_plate_geoms(body, obj, float(obj["mass"]), obj["friction"], z_offset=-half[2])
            meta[name] = {"kind": "plate", "extents": size.tolist(), "role": obj["role"],
                          "R": obj["R"] * scale, "H": obj["H"] * scale, "r_well": obj["r_well"] * scale,
                          "floor_z_local": -half[2] + (obj["foot_h"] + obj["t"]) * scale}
            continue
        if obj["kind"] == "container":
            wall = float(obj["wall"])
            if not 0 < wall < min(half):
                raise ValueError(f"scene.objects.{name}.wall must be positive and smaller than half its size")
            hx, hy, hz = half
            if obj.get("shape") == "rounded":
                from .container import add_rounded_container
                add_rounded_container(spec, body, obj)
                meta[name] = {"kind": obj["kind"], "extents": size.tolist(), "role": obj["role"]}
                continue
            parts = [("bottom", [hx, hy, wall / 2], [0, 0, -hz + wall / 2])]
            for sign in (-1, 1):
                parts.append((f"x{sign}", [wall / 2, hy, hz - wall / 2],
                              [sign * (hx - wall / 2), 0, wall / 2]))
                parts.append((f"y{sign}", [hx - wall, wall / 2, hz - wall / 2],
                              [0, sign * (hy - wall / 2), wall / 2]))
        elif obj["kind"] == "cube":
            parts = [("box", half, [0, 0, 0])]
        else:
            raise ValueError(f"Unsupported pick_cube prop kind: {obj['kind']}")
        volume = sum(8 * np.prod(half_size) for _, half_size, _ in parts)
        for suffix, half_size, pos in parts:
            geom = _add_box(body, f"{name}_{suffix}", half_size, pos, rgba=obj["rgba"], group=G_OBJECT)
            geom.density = float(obj["mass"]) / volume
            geom.friction = obj["friction"]
            if obj.get("specular") is not None:
                material = spec.add_material()
                material.name = f"{name}_{suffix}_material"
                material.rgba = obj["rgba"]
                material.specular = float(obj["specular"])
                material.shininess = float(obj.get("shininess", 0.2))
                geom.material = material.name
        meta[name] = {"kind": obj["kind"], "extents": size.tolist(), "role": obj["role"]}
    return meta


def _breads(cfg: dict, mode: str, sides: List[str]) -> Dict[str, dict]:
    sc = cfg["scene"]
    if mode == "single":
        return {"right": sc["single"]["bread"]}
    return {s: sc["bread"][s] for s in sides}


def _bread_scale(bd: dict) -> float:
    """scene.bread.<side>.scale: uniform scale of one bread (1 = the measured size)."""
    return float(bd.get("scale", 1.0))


def _scaled(mesh_name: str, scale: float) -> str:
    """Mesh name of a scaled bread; the unscaled name (and so the unchanged XML) at scale 1."""
    return mesh_name if scale == 1.0 else f"{mesh_name}_s{round(scale * 1e4):05d}"


def _mesh_extents(kind: str) -> np.ndarray:
    import trimesh
    m = trimesh.load(os.path.join(ASSETS, "objects", kind, f"{kind}.obj"), force="mesh", process=False)
    return np.asarray(m.extents)
