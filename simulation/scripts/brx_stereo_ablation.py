"""Run or report the frozen single-arm BRX stereo ablation."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from typing import NamedTuple

import yaml

SIM = Path(__file__).resolve().parents[1]
REPO = SIM.parent
sys.path.insert(0, str(SIM))

from humanego_sim.pick_cube_evaluation import load_study, read_results, write_json  # noqa: E402
from humanego_sim.stats import check_seed, paired, scene_bootstrap_ci, wilson  # noqa: E402

SCENES = {"box": SIM / "configs/pick_cube_brx.yaml", "plate": SIM / "configs/pick_cube_plate_brx.yaml"}
CHECKPOINTS = {"cube_stereo": "./runs/pick_cube/anchor_stereo/latest.pt",
               "plate_stereo": "./runs/pick_cube_plate/humanego_anchor/latest.pt"}
N_SCENES, SCENE_SEED, POLICY_SEEDS = 100, 9001, [0, 1, 2]
ASSISTS = ("grasp_assist", "release_assist", "withdrawal")
FAILURE_REASONS = ("not_grasped", "not_lifted", "unstable_grasp", "dropped_in_transit", "not_released",
                   "outside_container", "not_settled", "withdrawal_blocked", "placement_failed", "error")


class Group(NamedTuple):
    model: str
    scene: str
    assist: str

    @property
    def name(self) -> str:
        return "__".join(self)


GROUPS = tuple(Group(model, scene, assist) for assist in ("assisted", "pure")
               for model, scene in (("cube_stereo", "box"), ("plate_stereo", "plate"),
                                    ("cube_stereo", "plate"), ("plate_stereo", "box")))
COMPARISONS = [(group, group._replace(assist="pure")) for group in GROUPS if group.assist == "assisted"] + [
    (Group("cube_stereo", scene, assist), Group("plate_stereo", scene, assist))
    for scene in SCENES for assist in ("assisted", "pure")]


def evaluate_command(group: Group, root: Path, trials: Path, checkpoint: str,
                     workers: int, device: str, retry_errors: bool = False) -> list[str]:
    directory = root / group.name
    cmd = [sys.executable, str(SIM / "scripts/evaluate.py"), "--out", str(directory),
           "--workers", str(workers), "--device", device, "--final"]
    if (directory / "protocol.json").is_file():
        return cmd + (["--resume", "--retry-errors"] if retry_errors else ["--resume"])
    overrides = {"policy.ckpt": checkpoint}
    if group.assist == "pure":
        overrides.update({f"control.{assist}.enabled": False for assist in ASSISTS})
    cmd += ["--config", str(SCENES[group.scene]), "--mode", "single", "--trials", str(trials)]
    for key, value in overrides.items():
        cmd.extend(("--set", f"{key}={json.dumps(value)}"))
    return cmd


def shared_trials(root: Path, scene: str) -> Path:
    path = root / f"trials_{scene}.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    for group in GROUPS:
        if group.scene == scene and (root / group.name / "protocol.json").is_file():
            _, _, frozen, _ = load_study(root / group.name, verify_runtime=False)
            if manifest is not None and frozen != manifest:
                raise ValueError(f"{group.name} has different trials from {path.name}; use a new --out-root")
            manifest = frozen
    check_seed([SCENE_SEED], final=True)
    if manifest is None:
        from humanego_sim.env import load_config
        from humanego_sim.pick_cube_sampling import make_trials

        cfg = load_config(str(SCENES[scene]), {"mode": "single"})
        sampling_path = SCENES[scene].parent / cfg["evaluation"]["sampling"]
        sampling = yaml.safe_load(sampling_path.read_text(encoding="utf-8"))
        manifest = make_trials(cfg, sampling, N_SCENES, SCENE_SEED, POLICY_SEEDS)
    if (manifest["n_scenes"], manifest["scene_seed"], manifest["policy_seeds"]) != (N_SCENES, SCENE_SEED, POLICY_SEEDS):
        raise ValueError(f"{path.name} has different scene or seed settings; use a new --out-root")
    if not path.exists():
        write_json(path, manifest)
    return path


def model_checkpoint(root: Path, model: str, requested: str | None) -> str:
    paths = set()
    for group in GROUPS:
        protocol = root / group.name / "protocol.json"
        if group.model == model and protocol.is_file():
            paths.add(Path(json.loads(protocol.read_text(encoding="utf-8"))["checkpoint"]["path"]))
    if requested is not None:
        paths.add((REPO / Path(requested).expanduser()).resolve())
    if len(paths) > 1:
        raise ValueError(f"{model} has different checkpoint paths; use a new --out-root")
    return str(next(iter(paths))) if paths else CHECKPOINTS[model]


def completed_scenes(rows: list[dict], seeds: list[int]) -> dict:
    outcomes = {}
    for row in rows:
        trial = row["trial"]
        outcomes.setdefault(trial["scene_id"], {})[str(trial["policy_seed"])] = int(row["success"])
    return {scene: values for scene, values in outcomes.items() if len(values) == len(seeds)}


def group_summary(group: Group, rows: list[dict], manifest: dict | None) -> tuple[dict, list[dict]]:
    valid = [row for row in rows if row["status"] != "error"]
    n = len(rows)
    successes = sum(row["success"] for row in rows)
    seeds = manifest["policy_seeds"] if manifest else POLICY_SEEDS
    outcomes = completed_scenes(rows, seeds)
    per_seed = {}
    for seed in seeds:
        seed_rows = [row for row in rows if row["trial"]["policy_seed"] == seed]
        per_seed[str(seed)] = {"completed": len(seed_rows), "successes": sum(row["success"] for row in seed_rows)}
    counts = {key: sum(row["physical"][field] for row in valid)
              for key, field in (("physical_grasp", "secure_grasp"), ("lift", "lifted"), ("transport", "transported"))}
    sides = [row["per_side"]["right"] for row in valid]
    counts["placed"] = sum(side["inside_container"] and side["settled"] for side in sides)
    counts["released"] = sum(side["released"] for side in sides)
    summary = {"group": group.name, **group._asdict(),
               "planned": len(manifest["trials"]) if manifest else N_SCENES * len(seeds),
               "completed": n, "errors": n - len(valid), "successes": successes,
               "success_rate": successes / n if n else None, "wilson95": wilson(successes, n) if n else None,
               "complete_scenes": len(outcomes),
               "scene_bootstrap95": scene_bootstrap_ci(outcomes, seed=manifest["scene_seed"]) if outcomes else None,
               "per_policy_seed": per_seed, **counts,
               "median_wall_s": median(row["wall"] for row in valid) if valid else None,
               "failure_modes": dict(Counter(row["failure_reason"] for row in rows if not row["success"]))}
    return summary, [{"idx": scene, "per_side": {seed: {"success": bool(ok)} for seed, ok in values.items()}}
                     for scene, values in outcomes.items()]


def write_report(root: Path, run_errors: dict | None = None) -> dict:
    summaries, outcomes, protocols = {}, {}, {}
    for group in GROUPS:
        directory = root / group.name
        rows, manifest, issue = [], None, None
        if (directory / "protocol.json").exists():
            try:
                _, _, manifest, protocol = load_study(directory, verify_runtime=False)
                rows = list(read_results(directory, manifest, protocol).values())
                protocols[group] = protocol
            except (OSError, ValueError, KeyError) as error:
                issue = str(error)
        summaries[group], outcomes[group] = group_summary(group, rows, manifest)
        if issue is not None:
            summaries[group]["report_error"] = issue
        if group in (run_errors or {}):
            summaries[group]["run_error"] = run_errors[group]

    comparisons = []
    for a, b in COMPARISONS:
        first, second = protocols.get(a), protocols.get(b)
        result = {"a": a.name, "b": b.name, "n_scenes": 0}
        if first and second:
            if first["trials_sha256"] != second["trials_sha256"]:
                result["error"] = "Different frozen trial manifests"
            elif a.model == b.model and first["checkpoint"] != second["checkpoint"]:
                result["error"] = "Different frozen checkpoints for the same model"
            else:
                result.update(paired(outcomes[a], outcomes[b], seed=SCENE_SEED))
        comparisons.append(result)

    summary = {"design": {"mode": "single", "n_scenes": N_SCENES, "scene_seed": SCENE_SEED,
                          "policy_seeds": POLICY_SEEDS},
               "groups": list(summaries.values()), "paired_comparisons": comparisons}
    write_json(root / "ablation_summary.json", summary)
    (root / "ablation_summary.md").write_text(markdown_report(summary), encoding="utf-8")
    return summary


def markdown_report(summary: dict) -> str:
    def interval(ci, signed=False):
        fmt = "+.1%" if signed else ".1%"
        return f"[{ci[0]:{fmt}}, {ci[1]:{fmt}}]" if ci else "—"

    def table(headers):
        return ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]

    def row(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    groups = summary["groups"]
    lines = ["# BRX stereo ablation", "",
             "Success rates use completed trials, with errors counted as failures. Bootstrap intervals and paired "
             "comparisons use scenes with all three policy seeds complete. The paired bootstrap resamples scenes "
             "and McNemar counts discordant trials.",
             "Physical grasp means sustained bilateral contact during lift. Placed means the cube finished inside "
             "the destination and settled. Milestones are counts. Median wall time uses non-error trials.",
             "Pure disables grasp assist, release assist, and withdrawal. Both modes retain the BRX controller defaults "
             "for forced lift and episode wrap-up.", ""]
    lines += table(["Group", "Model", "Scene", "Assist", "Completed/Planned", "Errors",
                    "Success Rate (Wilson 95% CI)", "Scene Bootstrap 95% CI", "Seed 0 / Seed 1 / Seed 2",
                    "Physical Grasp", "Lift", "Transport", "Placed", "Released", "Median Wall(s)"])
    for group in groups:
        seeds = []
        for seed in POLICY_SEEDS:
            values = group["per_policy_seed"].get(str(seed), {})
            n = values.get("completed", 0)
            seeds.append(f"{values['successes']}/{n} ({values['successes'] / n:.1%})" if n else "—")
        rate = group["success_rate"]
        success = f"{rate:.1%} {interval(group['wilson95'])}" if rate is not None else "—"
        wall = group["median_wall_s"]
        lines.append(row([group[key] for key in ("group", "model", "scene", "assist")] + [
            f"{group['completed']}/{group['planned']}", group["errors"], success,
            interval(group["scene_bootstrap95"]), " / ".join(seeds),
            *[group[key] for key in ("physical_grasp", "lift", "transport", "placed", "released")],
            f"{wall:.2f}" if wall is not None else "—"]))

    reasons = set().union(*(group["failure_modes"] for group in groups))
    lines += ["", "## Failure reasons", "", *table(["Reason", *[group["group"] for group in groups]])]
    for reason in (*FAILURE_REASONS, *sorted(reasons - set(FAILURE_REASONS))):
        lines.append(row([reason, *[group["failure_modes"].get(reason, 0) for group in groups]]))

    lines += ["", "## Paired comparisons", "", *table([
        "A", "B", "Paired Scenes / Trials", "A Success", "B Success", "A − B (pp)",
        "Paired Scene Bootstrap 95% CI", "A-only / B-only", "McNemar p"])]
    for comparison in summary["paired_comparisons"]:
        cells = [comparison["a"], comparison["b"]]
        if comparison["n_scenes"]:
            cells += [f"{comparison['n_scenes']} / {comparison['n_arms']}", f"{comparison['rate_a']:.1%}",
                      f"{comparison['rate_b']:.1%}", f"{comparison['diff'] * 100:+.1f}",
                      interval(comparison["boot95"], signed=True),
                      f"{comparison['a_only']} / {comparison['b_only']}", f"{comparison['mcnemar_p']:.3g}"]
        else:
            cells += [comparison.get("error", "0 / 0"), *(["—"] * 6)]
        lines.append(row(cells))
    issues = [f"- `{group['group']}` {group[key]}" for group in groups for key in ("run_error", "report_error")
              if key in group]
    if issues:
        lines += ["", "## Execution and report errors", "", *issues]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=SIM / "runs/brx_stereo_ablation")
    parser.add_argument("--cube-ckpt", help=f"default {CHECKPOINTS['cube_stereo']}")
    parser.add_argument("--plate-ckpt", help=f"default {CHECKPOINTS['plate_stereo']}")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--groups", nargs="+", choices=[group.name for group in GROUPS])
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.out_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        summary = write_report(root)
        return int(any("report_error" in group for group in summary["groups"])
                   or any("error" in comparison for comparison in summary["paired_comparisons"]))

    requested = {"cube_stereo": args.cube_ckpt, "plate_stereo": args.plate_ckpt}
    trials, errors = {}, {}
    for group in GROUPS:
        if args.groups and group.name not in args.groups:
            continue
        print(f"[BRX ablation] {group.name}", flush=True)
        try:
            if group.scene not in trials:
                trials[group.scene] = shared_trials(root, group.scene)
            checkpoint = model_checkpoint(root, group.model, requested[group.model])
            cmd = evaluate_command(group, root, trials[group.scene], checkpoint, args.workers, args.device,
                                   args.retry_errors)
            subprocess.run(cmd, cwd=REPO, check=True)
        except subprocess.CalledProcessError as error:
            errors[group] = f"evaluate.py exited with status {error.returncode}"
        except (OSError, ValueError, KeyError) as error:
            errors[group] = str(error)
        if group in errors:
            print(f"[BRX ablation] {group.name}: {errors[group]}", file=sys.stderr, flush=True)
        write_report(root, errors)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
