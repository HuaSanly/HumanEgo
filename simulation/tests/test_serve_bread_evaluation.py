"""Serve-bread layouts and scores use the existing frozen batch machinery."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from humanego_sim.env import SIM_ROOT, load_config
from humanego_sim import pick_cube_evaluation as evaluation
from humanego_sim.serve_bread_evaluation import make_trials, validate_inputs


@pytest.fixture
def bread_inputs(tmp_path):
    from conftest import robot_available
    if not robot_available("brx20260825"):
        pytest.skip("BRX assets not imported")
    cfg = load_config(str(Path(SIM_ROOT) / "configs/serve_bread_brx.yaml"), {"mode": "single"})
    checkpoint = tmp_path / "weights/latest.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"test weights")
    (checkpoint.parent / "config.json").write_text("{}")
    (checkpoint.parent / "dataset_stats.json").write_text("{}")
    cfg["policy"]["ckpt"] = str(checkpoint)
    sampling = yaml.safe_load((Path(SIM_ROOT) / "configs/eval_serve_bread_brx.yaml").read_text())
    return cfg, sampling


def test_bread_trials_keep_scene_and_environment_paired(bread_inputs):
    cfg, sampling = bread_inputs
    before = copy.deepcopy(cfg)
    manifest = make_trials(cfg, sampling, 4, 7777, [0, 1, 2])
    assert cfg == before
    assert manifest["trials"] == make_trials(cfg, sampling, 6, 7777, [0, 1, 2])["trials"][:12]
    for index in range(0, 12, 3):
        group = manifest["trials"][index:index + 3]
        assert set(group[0]["scene"]) == {"bread_right", "plate"}
        assert [t["policy_seed"] for t in group] == [0, 1, 2]
        assert all(t["scene"] == group[0]["scene"] and t["env_seed"] == group[0]["env_seed"] for t in group)
    validate_inputs(cfg, sampling, manifest)
    manifest["trials"][0]["scene"]["bread_right"] = manifest["trials"][0]["scene"]["plate"].copy()
    with pytest.raises(ValueError, match="objects_overlap"):
        validate_inputs(cfg, sampling, manifest)


@pytest.mark.parametrize("secure,opening,placed,expected", [
    (True, 1.0, True, True), (False, 1.0, True, False),
    (True, 0.3, True, False), (True, 1.0, False, False)])
def test_bread_batch_requires_physical_grasp_and_placement(tmp_path, bread_inputs, secure, opening, placed, expected):
    cfg, sampling = bread_inputs
    manifest = make_trials(cfg, sampling, 1, 7777, [0])
    root = tmp_path / "study"
    protocol = evaluation.prepare_study(root, cfg, sampling, manifest, "cpu")
    trial = manifest["trials"][0]
    side = {"success": placed, "on_plate": placed, "released": True, "done_reason": "timeout"}
    value = SimpleNamespace(success=placed, per_side={"right": side}, duration=40, wall_time=1, metrics={"ik_fail": 0})
    env = SimpleNamespace(measurements={"both_pads": True, "max_lift_duration": .3,
        "max_secure_duration": .2 if secure else 0, "max_horizontal": .1},
        telemetry=[{"forces": [0, 0]}], arms={"right": SimpleNamespace(get_gripper_q=lambda: opening)})

    def run(**kwargs):
        assert kwargs["policy_seed"] == 0 and not kwargs["intro"]
        evaluation.write_json(Path(kwargs["log_dir"]) / "episode.json", {"meta": {"result": {
            "success": placed, "per_side": {"right": side.copy()}}}, "frames": [], "policy": []})
        return value

    evaluation.STATE.clear()
    evaluation.STATE.update(root=root, cfg=cfg, runner=SimpleNamespace(run=run), env=env)
    row = evaluation._run_trial(trial)
    assert row["success"] is expected and row["status"] != "error"
    summary = evaluation.summarize(root, manifest, protocol)
    assert summary["success_rate"] == float(expected) and "on_plate_rate" in summary
    assert "bread_right_x" in (root / "results.csv").read_text()
    assert "serve_bread 多轮评测" in (root / "report.md").read_text()
    assert json.loads((root / "episodes" / trial["trial_id"] / "contacts.json").read_text()) == env.telemetry
