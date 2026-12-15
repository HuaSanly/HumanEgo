import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

import brx_stereo_ablation as ablation
from conftest import robot_available
from humanego_sim.container import contains_points, contains_xy
from humanego_sim.env import SIM_ROOT, ServeBreadSim, load_config
from humanego_sim.pick_cube_evaluation import digest, write_json
from humanego_sim.pick_cube_sampling import _corners, layout_reason, make_trials
from humanego_sim.release_assist import release_geometry
from humanego_sim.scene import G_COLLISION, G_OBJECT, pick_cube_objects

CONFIGS = Path(SIM_ROOT) / "configs"
PLATE_CONFIG = CONFIGS / "pick_cube_plate_brx.yaml"


@pytest.fixture
def cfg():
    return load_config(str(PLATE_CONFIG), {"mode": "single"})


def sampling_config(cfg):
    return yaml.safe_load((CONFIGS / cfg["evaluation"]["sampling"]).read_text(encoding="utf-8"))


def test_plate_config_inherits_brx_and_keeps_the_container_role(cfg):
    box = load_config(str(CONFIGS / "pick_cube_brx.yaml"), {"mode": "single"})
    container = cfg["scene"]["objects"]["container"]
    assert cfg["robot"] == "brx20260825"
    assert container["kind"] == "plate" and container["shape"] == "rounded"
    assert container["role"] == "obj1"
    assert container["size"] == [0.245, 0.245, 0.03]
    assert cfg["policy"]["ckpt"] == "./runs/pick_cube_plate/humanego_anchor/latest.pt"
    for key in ("rig", "camera", "camera_intrinsics", "appearance", "physics", "perception", "control"):
        assert cfg[key] == box[key]
    for mode in ("single", "bimanual"):
        actual = pick_cube_objects(cfg, mode)
        expected = pick_cube_objects(box, mode)
        assert actual.pop("container")["pose"] == expected.pop("container")["pose"]
        assert actual == expected
    assert sampling_config(cfg) == sampling_config(box)


def test_plate_metadata_supplies_scaled_defaults(cfg):
    cfg["scene"]["objects"]["container"] = {"kind": "plate", "role": "obj1", "pose": [0.44, 0, 0], "scale": 0.5}
    plate = pick_cube_objects(cfg)["container"]
    assert plate["size"] == pytest.approx([0.1225, 0.1225, 0.015])
    assert plate["wall"] == pytest.approx(0.00425)
    assert plate["mass"] == 0.45
    assert plate["friction"] == [0.4, 0.01, 0.001]
    assert plate["rgba"] == [0.6, 0.69, 0.86, 1.0]
    assert not contains_xy(np.array([[0.07, 0, 0]]), plate)


@pytest.mark.parametrize("xy,bottom,expected_xy,expected", [
    ([0.0, 0.0], -0.0065, True, True),
    ([0.18, 0.0], -0.015, False, False),
    ([0.0, 0.0], -0.015, True, False),
    ([0.0, 0.0], 0.08, True, False),
    ([0.11, 0.0], 0.007, False, False),
    ([0.09, 0.09], 0.007, False, False),
])
def test_plate_containment(cfg, xy, bottom, expected_xy, expected):
    props = pick_cube_objects(cfg)
    plate = props["container"]
    points = _corners(props["cube"], [*xy, 0.0])
    points[:, 2] += bottom - points[:, 2].min()
    if expected:
        assert points[:, 2].max() > plate["size"][2] / 2
    assert contains_xy(points, plate) is expected_xy
    assert contains_points(points, plate) is expected


@pytest.mark.parametrize("x,bottom,reason", [(0.0, 0.025, ""), (0.0, 0.100, "too_high"),
                                             (0.104, 0.025, "outside_drop_region")])
def test_plate_drop_region_honors_radial_margin(cfg, x, bottom, reason):
    props = pick_cube_objects(cfg)
    cube = np.eye(4)
    cube[:3, 3] = [x, 0, bottom + props["cube"]["size"][2] / 2]
    assert release_geometry(cube, np.eye(4), props, 0.005, 0.08) == reason
    if reason == "outside_drop_region":
        assert release_geometry(cube, np.eye(4), props, 0, 0.08) == ""


@pytest.mark.parametrize("n", [20, 100])
def test_plate_geometric_sampling(cfg, n):
    sampling = sampling_config(cfg)
    plate = pick_cube_objects(cfg)["container"]
    bounds = _corners(plate, [0, 0, 0])
    assert np.ptp(bounds, axis=0) == pytest.approx(plate["size"])
    manifest = make_trials(cfg, sampling, n, 9001, [0, 1, 2])
    assert len(manifest["trials"]) == n * 3
    for index in range(0, n * 3, 3):
        batch = manifest["trials"][index:index + 3]
        assert [trial["policy_seed"] for trial in batch] == [0, 1, 2]
        assert all(trial["scene"] == batch[0]["scene"] and trial["env_seed"] == batch[0]["env_seed"] for trial in batch)
        assert layout_reason(batch[0]["scene"], cfg, sampling) == ""


@pytest.mark.parametrize("robot", [
    "trossen_wxai",
    pytest.param("brx20260825", marks=pytest.mark.skipif(not robot_available("brx20260825"), reason="BRX assets missing")),
])
def test_compiled_plate_mesh_and_resting_contacts(cfg, robot):
    cfg["robot"] = robot
    if robot == "trossen_wxai":
        cfg["rig"].pop("head_pose")
        cfg["rig"]["base_pose"]["right"]["position"] = [0, 1.2, -0.32104]
    env = ServeBreadSim(cfg, render=False)
    env.reset(settle=0)
    model, data = env.m, env.d
    plate = env.meta["objects"]["container"]
    assert plate["kind"] == "plate" and plate["floor_z_local"] == pytest.approx(-0.0065)
    assert env.meta["object_roles"] == {"obj1": ["container"], "obj2": ["cube"]}
    assert model.body_mass[env.obj_bodies["container"]] == pytest.approx(0.45)
    visual = model.geom("plate_vis").id
    assert model.geom_group[visual] == G_OBJECT
    assert model.geom_contype[visual] == model.geom_conaffinity[visual] == 0
    mesh = model.geom_dataid[visual]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    world_vertices = model.mesh_vert[start:start + count] @ data.geom_xmat[visual].reshape(3, 3).T + data.geom_xpos[visual]
    surface = env.meta["table_surface_z"]
    assert world_vertices[:, 2].min() == pytest.approx(surface + 0.0008, abs=1e-6)
    assert world_vertices[:, 2].max() == pytest.approx(surface + 0.0308, abs=1e-6)
    well = model.geom("plate_well").id
    rim_geoms = [model.geom(f"plate_rim{i}").id for i in range(28)]
    assert np.all(model.geom_group[[well, *rim_geoms]] == G_COLLISION)
    assert data.geom_xpos[well, 2] - model.geom_size[well, 1] == pytest.approx(surface + 0.0008)

    env.reset()
    assert env.object_lowest_z("container") == pytest.approx(surface, abs=0.002)
    table = model.geom("table_top").id
    assert any(set(contact.geom) == {table, well} for contact in data.contact[:data.ncon])
    cube_half = pick_cube_objects(cfg)["cube"]["size"][2] / 2
    centre = env.body_T_world("container") @ [0, 0, plate["floor_z_local"] + cube_half + 0.005, 1]
    env.place_object("cube", [*centre[:3], 1, 0, 0, 0])
    mujoco.mj_forward(model, data)
    env.step(int(0.4 / env.dt))
    local = np.linalg.inv(env.body_T_world("container")) @ [*env.object_pos("cube"), 1]
    assert local[2] - cube_half == pytest.approx(plate["floor_z_local"], abs=0.002)
    assert any(set(contact.geom) == {model.geom("cube_box").id, well} for contact in data.contact[:data.ncon])


def test_ablation_matrix_and_evaluate_command(tmp_path):
    names = [group.name for group in ablation.GROUPS]
    core = ["cube_stereo__box", "plate_stereo__plate", "cube_stereo__plate", "plate_stereo__box"]
    assert names == [f"{key}__{assist}" for assist in ("assisted", "pure") for key in core]
    trial_file = tmp_path / "trials_box.json"
    checkpoint = r'F:\path with spaces\model "x".pt'
    for group in (ablation.GROUPS[0], ablation.GROUPS[4]):
        cmd = ablation.evaluate_command(group, tmp_path, trial_file, checkpoint, 2, "cpu", retry_errors=True)
        overrides = dict(cmd[i + 1].split("=", 1) for i, arg in enumerate(cmd) if arg == "--set")
        assert json.loads(overrides.pop("policy.ckpt")) == checkpoint
        assert overrides == ({f"control.{name}.enabled": "false" for name in ablation.ASSISTS}
                             if group.assist == "pure" else {})
        assert cmd[cmd.index("--trials") + 1] == str(trial_file)
        assert cmd[cmd.index("--mode") + 1] == "single"
        assert "--final" in cmd and "--retry-errors" not in cmd
    directory = tmp_path / ablation.GROUPS[0].name
    directory.mkdir()
    (directory / "protocol.json").touch()
    resume = ablation.evaluate_command(ablation.GROUPS[0], tmp_path, trial_file, checkpoint, 2, "cpu", True)
    assert "--resume" in resume and "--retry-errors" in resume and "--final" in resume
    assert not any(arg in resume for arg in ("--config", "--trials", "--set", "--mode"))


def test_ablation_reuses_the_scene_trial_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ablation, "N_SCENES", 2)
    path = ablation.shared_trials(tmp_path, "plate")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "trials_plate.json" and len(manifest["trials"]) == 6
    assert manifest["scene_seed"] == 9001 and manifest["policy_seeds"] == [0, 1, 2]
    original = path.stat().st_mtime_ns
    assert ablation.shared_trials(tmp_path, "plate") == path
    assert path.stat().st_mtime_ns == original


def test_ablation_report_uses_frozen_results_and_paired_scenes(cfg, tmp_path):
    assisted, pure = ablation.COMPARISONS[1]
    manifest = make_trials(cfg, sampling_config(cfg), 2, 9001, [0, 1, 2])
    protocol = {f"{key}_sha256": digest(value) for key, value in (("config", {}), ("sampling", {}), ("trials", manifest))}
    protocol["checkpoint"] = {"path": "/missing/checkpoint.pt"}
    for group, statuses in ((assisted, ["success", "failure", "error", "success"]),
                            (pure, ["failure", "failure", "failure", "success", "success", "success"])):
        directory = tmp_path / group.name
        directory.mkdir()
        for name in ("config", "sampling"):
            (directory / f"{name}.yaml").write_text("{}", encoding="utf-8")
        write_json(directory / "trials.json", manifest)
        write_json(directory / "protocol.json", protocol)
        for trial, status in zip(manifest["trials"], statuses):
            success = status == "success"
            row = {"trial": trial, "protocol_sha256": digest(protocol), "status": status, "success": success,
                   "failure_reason": {"success": "success", "failure": "not_grasped", "error": "error"}[status],
                   "wall": 2 if status != "error" else 0.01,
                   "physical": {"secure_grasp": success, "lifted": success, "transported": success},
                   "per_side": {"right": {"inside_container": success, "settled": success, "released": success}}}
            episode = directory / "episodes" / trial["trial_id"]
            episode.mkdir(parents=True)
            write_json(episode / "result.json", row)

    summary = ablation.write_report(tmp_path)
    assert len(summary["groups"]) == len(summary["paired_comparisons"]) == 8
    result = next(group for group in summary["groups"] if group["group"] == assisted.name)
    assert result["completed"] == 4 and result["planned"] == 6 and result["errors"] == 1
    assert result["success_rate"] == 0.5 and result["complete_scenes"] == 1 and result["median_wall_s"] == 2
    assert result["failure_modes"] == {"not_grasped": 1, "error": 1}
    comparison = next(pair for pair in summary["paired_comparisons"] if pair["a"] == assisted.name)
    assert comparison["n_scenes"] == 1 and comparison["n_arms"] == 3
    assert comparison["diff"] == pytest.approx(1 / 3) and comparison["a_only"] == 1
    markdown = (tmp_path / "ablation_summary.md").read_text(encoding="utf-8")
    assert "Seed 0 / Seed 1 / Seed 2" in markdown and "## Paired comparisons" in markdown
    assert "withdrawal_blocked" in markdown and all(group.name in markdown for group in ablation.GROUPS)
    assert json.loads((tmp_path / "ablation_summary.json").read_text(encoding="utf-8"))["groups"][1]["errors"] == 1
