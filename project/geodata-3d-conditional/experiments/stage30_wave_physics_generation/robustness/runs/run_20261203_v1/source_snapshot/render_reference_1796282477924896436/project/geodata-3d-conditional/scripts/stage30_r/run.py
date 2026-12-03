"""Run Stage30-R in isolated roles against sealed Stage30 inputs."""

import argparse
import fcntl
from datetime import datetime
import os
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess
import sys
import time
import traceback


PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT.parents[1]
EXPERIMENT = PROJECT / "experiments/stage30_wave_physics_generation"
for path in (PROJECT, ROOT / "src", ROOT / "StructuralGeo-main/src"):
    sys.path.insert(0, str(path))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLBACKEND", "Agg")

from scripts.stage30.common import AssetError, NumericalError, ResourceLimit, file_sha256, read_json, write_json
from .support import json_state, optimization_firewall


PHASES = {
    "audit": "NECESSARY_CHECKS.json", "r1": "R1_SEALED.json", "r1_fwi": "R1/FWI_SEALED.json",
    "evaluate_r1": "evaluation/R1.json", "r0": "R0/SEALED.json",
    "r2_calibrate": "R2_CALIBRATION_SEALED.json", "r2_observe": "R2/OBSERVATION_SEALED.json",
    "r2_optimize": "R2_SEALED.json", "evaluate": "evaluation/EVALUATION.json",
    "render": "figures/FIGURE_MANIFEST.json", "verify": "VERIFICATION.json",
}
MILESTONE_PHASES = {"r2": ("r2_calibrate", "r2_observe", "r2_optimize"),
                    "all": tuple(PHASES)}
PHASES.update({"r2_reference": "evaluation/R2_REFERENCE.json", "render_reference": "figures_reference/VERIFICATION.json"})
ROLE = {"r1", "r1_fwi", "r2_calibrate", "r2_optimize"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def module_snapshot(run, phase):
    paths = sorted((PROJECT / "scripts/stage30_r").glob("*.py"))
    paths += sorted((PROJECT / "scripts/stage30").glob("*.py"))
    paths += [PROJECT / name for name in ("inference_runtime.py", "guidance/dflow.py", "model_train_sh_inference_cond.py")]
    if phase in {"render", "verify"}:
        paths += [path for path in (PROJECT / "geoviz").rglob("*") if path.is_file() and path.suffix in (".py", ".yaml")]
    tag = f"{phase}_{time.time_ns()}"
    hashes = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        output = run / "source_snapshot" / tag / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        copyfile(path, output)
        hashes[str(relative)] = file_sha256(output)
    write_json(run / "manifests" / f"{tag}_SOURCE.json", {"head": git("rev-parse", "HEAD"), "files": hashes})


def initialize(run, parent, cfg_path, config, args):
    protocol = run / "PROTOCOL.json"
    if protocol.exists():
        state = read_json(protocol)
        if not args.resume or state["config"] != config or state["parent"] != str(parent):
            raise AssetError("Resume requires the original config and parent run")
        return
    if args.resume and any(path.name != ".stage30_r.lock" for path in run.iterdir()):
        raise AssetError("No matching frozen protocol in the resume directory")
    spec = ROOT / "stage30R_final.md"
    write_json(protocol, {"id": config["id"], "config": config, "parent": str(parent),
               "task_document": str(spec), "task_sha256": file_sha256(spec),
               "config_sha256": file_sha256(cfg_path), "parent_config_sha256": file_sha256(parent / "RUN_CONFIG.json"),
               "git_head": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"), "remote": git("remote", "-v"),
               "worktree": git("status", "--short"), "repository_instructions_sha256": file_sha256(ROOT / "AGENTS.md")})
    now = time.time()
    start = datetime.fromisoformat(args.audit_started).timestamp() if args.audit_started else now
    if start > now:
        raise ValueError("Audit start is in the future")
    write_json(run / "RESOURCE_PLAN.json", {"first_audit_epoch_s": start, "initialized_epoch_s": now,
               "deadline_epoch_s": start + config["wall_clock_seconds"], "wall_seconds": config["wall_clock_seconds"],
               "evaluation_reserve_seconds": config["evaluation_reserve_seconds"], "margin_factor": config["resource_margin"],
               "priority": ["two R1 seeds", "R1 independent evaluation", "R0", "R2 calibration and authorized extension", "figures"]})
    (run / "DECISIONS.md").write_text(
        "# Stage30-R 冻结决策\n\n"
        "- R2 校准炮固定为 0、9。\n"
        "- R2 H 带信噪比按方案 2。用一次滤波的高斯噪声注入，用再次滤波后的训练有效能量定标，留出共用尺度。\n"
        "- 深度按各柱的公开地表与原模型底面划分三个等宽相对深度层。\n"
        "- 科学状态依次匹配 RESOURCE_LIMITED、POSITIVE、CEILING_LIMITED、MIXED、NEGATIVE。主 mIoU 使用共同类别并集。\n"
        "- R2 的主要物理证据来自独立 h/3 算子的真实留出评分。\n"
        "- 相对下降切换至绝对阈值的数学交点为 1e-4。随机数命名空间使用 SeedSequence([30032, 302])。\n",
        encoding="utf-8",
    )


def dispatch(phase, run, parent, config):
    if phase in ROLE:
        optimization_firewall(parent, run, phase)
    if phase == "audit":
        from .audit import audit
        return audit(run, parent)
    if phase == "r1":
        from .continue_source import r1
        return r1(run, parent, config)
    if phase == "r1_fwi":
        from .invert import r1_fwi
        return r1_fwi(run, parent, config)
    if phase in {"evaluate_r1", "evaluate"}:
        from .evaluate import evaluate
        return evaluate(run, parent, config, phase)
    if phase == "r0":
        from .diagnostics import r0
        return r0(run, parent, config)
    if phase in {"r2_calibrate", "r2_observe", "r2_optimize"}:
        from . import refine
        return getattr(refine, phase)(run, parent, config)
    if phase == "render":
        from .render import render
        return render(run, parent, config)
    if phase == "r2_reference":
        from .refine import r2_reference
        return r2_reference(run, parent, config)
    if phase == "render_reference":
        from .render import render_reference
        return render_reference(run, parent, config)
    from .delivery import verify
    return verify(run, parent)


def worker(args, run, parent, config):
    phase = args.phase
    if (run / PHASES[phase]).exists():
        print(f"{phase}: reusing {PHASES[phase]}", flush=True)
        return 0
    if phase != "audit" and not (run / PHASES["audit"]).exists():
        raise AssetError("Phase requires verified original inputs")
    if phase in {"r2_observe", "r2_optimize"}:
        cal = read_json(run / PHASES["r2_calibrate"])
        if cal["status"] != "PASSED":
            if phase == "r2_optimize":
                write_json(run / PHASES["r2_optimize"], {"status": cal["status"], "reason": cal["reason"],
                           "new_truth_observation_created": False, "optimization_started": False})
            print(f"{phase} skipped: {cal['status']}", flush=True)
            return 0
    started = time.time()
    json_state(run / "RUN_STATUS.json", {"status": "RUNNING", "phase": phase, "pid": os.getpid(), "started_epoch_s": started})
    invocation = [sys.executable, "-m", "scripts.stage30_r.run", *sys.argv[1:]]
    with (run / "COMMANDS.md").open("a", encoding="utf-8") as log:
        logged = [value for value in invocation if value != "--worker"]
        log.write(f"\n## {phase} · {datetime.now().astimezone().isoformat()}\n\n    cd {shlex.quote(str(PROJECT))}\n    {shlex.join(logged)}\n")
    module_snapshot(run, phase)
    try:
        dispatch(phase, run, parent, config)
        seal_path = run / PHASES[phase]
        if not seal_path.exists():
            raise RuntimeError(f"Phase returned without seal {seal_path}")
        seal = read_json(seal_path)
        status = {"status": seal.get("status", "PHASE_COMPLETED"), "phase": phase,
                  "started_epoch_s": started, "ended_epoch_s": time.time(), "seal": PHASES[phase]}
        json_state(run / "RUN_STATUS.json", status)
        print(f"{phase}: {status['status']} ({time.time() - started:.2f}s)", flush=True)
    except Exception as exc:
        status = ("BLOCKED_ASSET_OR_ENGINE" if isinstance(exc, (AssetError, FileNotFoundError)) else
                  "PARTIAL_RESOURCE_LIMIT" if isinstance(exc, ResourceLimit) else
                  "FAILED_NUMERICS" if isinstance(exc, NumericalError) else "FAILED_EXECUTION")
        failure = {"status": status, "phase": phase, "reason": str(exc), "epoch_s": time.time(),
                   "traceback": traceback.format_exc()}
        json_state(run / "RUN_STATUS.json", failure)
        json_state(run / "manifests" / f"{phase}_LAST_FAILURE.json", failure)
        raise
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "configs/stage30_r_v1.json")
    parser.add_argument("--phase", choices=(*PHASES, *MILESTONE_PHASES), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit-started", help="Initial read-only audit time, ISO 8601")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    parent, run, cfg_path = args.parent_run.resolve(strict=True), args.run_dir.resolve(), args.config.resolve(strict=True)
    if run.is_relative_to(parent.parent) or parent.is_relative_to(run) or run.is_relative_to(EXPERIMENT / "visualizations"):
        parser.error("Run path must be independent of the old history")
    config = read_json(cfg_path)
    if args.worker:
        return worker(args, run, parent, config)
    if run.exists() and not args.resume:
        parser.error("Select a new output path or explicitly resume")
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".stage30_r.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initialize(run, parent, cfg_path, config, args)
        flags = ["--run-dir", str(run), "--parent-run", str(parent), "--config", str(cfg_path), "--resume", "--worker"]
        for phase in MILESTONE_PHASES.get(args.phase, (args.phase,)):
            subprocess.run([sys.executable, "-m", "scripts.stage30_r.run", *flags, "--phase", phase],
                           cwd=PROJECT, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
