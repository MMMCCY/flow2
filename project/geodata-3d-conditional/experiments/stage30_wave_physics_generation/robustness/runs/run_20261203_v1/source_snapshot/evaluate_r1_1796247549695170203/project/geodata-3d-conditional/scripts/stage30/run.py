"""Stage30 demo_final_v1 phase CLI with isolated execution and immutable seals."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback


PROJECT = Path(__file__).resolve().parents[2]
REPO = PROJECT.parents[1]
for path in (PROJECT, REPO / "src", REPO / "StructuralGeo-main/src"):
    sys.path.insert(0, str(path))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLBACKEND", "Agg")

from scripts.stage30.common import (
    EXPERIMENT, PROFILE, AssetError, NumericalError, ResourceLimit, assets, file_sha256,
    inference_firewall, read_json, time_left, write_json,
)


PHASES = ("audit", "prepare", "observe", "baseline", "invert", "generate", "evaluate", "render", "verify")
SEALS = {
    "audit": "NECESSARY_CHECKS.json", "prepare": "manifests/INPUTS_PUBLIC.json",
    "observe": "manifests/TRAIN_SEALED.json", "baseline": "baseline/BASELINE_SEALED.json",
    "invert": "INVERSION_SEALED.json", "generate": "GENERATION_SEALED.json",
    "evaluate": "evaluation/EVALUATION.json", "render": "figures/FIGURE_MANIFEST.json", "verify": "VERIFICATION.json",
}


def initialize(run, config):
    if not (run / "RESOURCE_BUDGET.json").exists():
        earlier = os.getenv("STAGE30_FIRST_AUDIT_ISO")
        now = time.time()
        start = datetime.fromisoformat(earlier).timestamp() if earlier else now
        write_json(run / "RESOURCE_BUDGET.json", {
            "first_audit_epoch_s": start, "timestamp_kind": "conservative initial-audit lower bound" if earlier else "measured start",
            "cli_initialized_epoch_s": now, "deadline_epoch_s": start + config["resources"]["wall_clock_budget_s"],
            "budget_s": config["resources"]["wall_clock_budget_s"],
        })
    protocol_path = run / "PROTOCOL.json"
    if not protocol_path.exists():
        protocol = read_json(EXPERIMENT / "PROTOCOL.json")
        for entry in protocol["files"].values():
            if file_sha256(REPO / entry["path"]) != entry["sha256"]:
                raise AssetError(f"Predevelopment protocol hash mismatch: {entry['path']}")
        protocol.update(record_type="formal_run_protocol", run_id=run.name, run_config=config)
        if (run / "RUN_CONFIG.json").exists():
            protocol["run_config_sha256"] = file_sha256(run / "RUN_CONFIG.json")
            protocol["run_decisions_sha256"] = file_sha256(run / "DECISIONS.md")
        write_json(protocol_path, protocol)
    elif read_json(protocol_path)["run_config"] != config:
        raise AssetError("Explicit resume requires the original frozen config")


def dispatch(phase, run, config):
    if phase == "audit":
        from scripts.stage30.audit import acceptance, environment
        environment(run)
        acceptance(run, config)
        return

    if phase == "prepare":
        from scripts.stage30.prepare import prepare
        function = prepare
    elif phase == "observe":
        from scripts.stage30.wave import observe
        function = observe
    elif phase == "baseline":
        from scripts.stage30.flow import baseline
        function = baseline
    elif phase in {"invert", "generate"}:
        from scripts.stage30 import optimize
        function = getattr(optimize, phase)
    else:
        from scripts.stage30 import postprocess
        function = getattr(postprocess, phase)
    if phase in {"baseline", "invert", "generate"}:
        inference_firewall(run, phase)
    function(run, config)


def run_phase(phase, run, config):
    if (run / SEALS[phase]).exists():
        if phase == "audit" and read_json(run / SEALS[phase])["status"] != "passed":
            raise NumericalError("Recorded numerical acceptance failed")
        print(f"{phase}: reuse {SEALS[phase]}", flush=True)
        return
    for previous in PHASES[:PHASES.index(phase)]:
        if not (run / SEALS[previous]).exists():
            raise AssetError(f"{phase} requires completed {previous}")
    if phase != "audit" and read_json(run / SEALS["audit"])["status"] != "passed":
        raise NumericalError("Production phases require passed numerical acceptance")
    if time_left(run) <= 0:
        raise ResourceLimit("Stage30 wall-clock deadline reached")
    started = time.time()
    print(f"{datetime.now().astimezone().isoformat()} {phase} start {run}", flush=True)
    write_json(run / "RUN_STATUS.json", {"state": "IN_PROGRESS", "phase": phase, "pid": os.getpid(),
               "started_epoch_s": started}, replace=True)
    manifest_path = run / f"manifests/{phase}_SOURCE.json"
    source_paths = sorted((PROJECT / "scripts/stage30").glob("*.py"))
    source_paths += [PROJECT / path for path in (
        "boreholes.py", "inference_runtime.py", "model_train_sh_inference_cond.py",
        "guidance/dflow.py", "guidance/probability_sampling.py", "guided_geophysical_sampling.py",
    )]
    if manifest_path.exists():
        manifest_path = run / f"manifests/{phase}_SOURCE_{time.time_ns()}.json"
    write_json(manifest_path, assets(REPO, source_paths))
    dispatch(phase, run, config)
    if not (run / SEALS[phase]).exists():
        raise RuntimeError(f"{phase} returned without its expected seal")
    ended = time.time()
    state = {"state": "PHASE_COMPLETED", "phase": phase, "started_epoch_s": started,
             "ended_epoch_s": ended, "elapsed_s": ended - started, "seal": SEALS[phase]}
    write_json(run / f"manifests/{phase}_TIMING.json", state)
    if phase == "verify":
        state["state"] = read_json(run / "evaluation/EVALUATION.json")["status"]
    write_json(run / "RUN_STATUS.json", state, replace=True)
    print(f"{datetime.now().astimezone().isoformat()} {phase} sealed in {ended - started:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=[PROFILE], default=PROFILE)
    parser.add_argument("--phase", choices=["all", *PHASES], default="all")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = (args.run_dir or EXPERIMENT / "runs" / f"run_{datetime.now():%Y%m%d_%H%M%S}").resolve()
    if run.exists() and not args.resume:
        parser.error(f"{run} exists; use --resume or a new --run-dir")
    if not run.is_relative_to(EXPERIMENT / "runs"):
        parser.error("--run-dir must be inside the Stage30 runs directory")
    run.mkdir(parents=True, exist_ok=True)
    print(f"Stage30 run directory: {run}", flush=True)
    config = read_json(EXPERIMENT / "configs" / f"{args.profile}.json")
    if (run / "RUN_CONFIG.json").exists():
        authorized = read_json(run / "RUN_CONFIG.json")
        if run.name != "run_20261202_v2" or authorized != {
            **config, "geology": {**config["geology"], "native_fold_amplitude_m": [188.5, 217.75]},
        }:
            raise AssetError("Unexpected scientific change in the run-specific configuration")
        config = authorized
    initialize(run, config)
    line = " ".join(shlex.quote(s) for s in [sys.executable, *sys.argv])
    with (run / "COMMANDS.md").open("a", encoding="utf-8") as log:
        log.write(f"\n{datetime.now().astimezone().isoformat()}\n\n\x60\x60\x60bash\n{line}\n\x60\x60\x60\n")

    if args.phase == "all":
        for phase in PHASES:
            command = [sys.executable, str(Path(__file__).resolve()), "--profile", args.profile,
                       "--run-dir", str(run), "--phase", phase, "--resume"]
            result = subprocess.run(command, cwd=REPO, check=False)
            if result.returncode:
                return result.returncode
        return 0
    try:
        run_phase(args.phase, run, config)
        return 0
    except Exception as exc:
        traceback.print_exc()
        kind = ("BLOCKED_ASSET_OR_ENGINE" if isinstance(exc, (AssetError, ImportError)) else
                "PARTIAL_RESOURCE_LIMIT" if isinstance(exc, (ResourceLimit, MemoryError)) else "FAILED_NUMERICS")
        write_json(run / "RUN_STATUS.json", {"state": kind, "phase": args.phase, "reason": str(exc),
                   "epoch_s": time.time(), "traceback": traceback.format_exc()}, replace=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
