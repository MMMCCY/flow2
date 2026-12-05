"""Command line for the research presentation figures."""

import argparse
import fcntl
import os
import shlex
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for package in ("src", "StructuralGeo-main/src"):
    sys.path.insert(0, str(PROJECT_ROOT.parents[1] / package))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from geoviz.export import write_json
from geoviz.styles import plot_context
from scripts.stage30.common import PROJECT, read_json

from .assets import NEW_SEEDS, Data, audit
from .render import Figures

TASKS = ("conditions", "property_mapping", "acquisition", "guidance_trajectory", "geology_comparison",
         "seismic_comparison", "fwi_comparison", "flow_trajectory", "wavefield", "samples", "realizations", "stage28")
OUTPUTS = PROJECT / "experiments/research_presentation_visualization"


def existing(path, default):
    return read_json(path) if path.is_file() else default


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("audit", *TASKS, "verify", "all"), default="all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, choices=NEW_SEEDS, action="append", help="New F04 seed; default: 2026 and 2027")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--compute-only", action="store_true", help="Run F03, F04 or F07 supplemental computation without plotting")
    args = parser.parse_args()
    if args.compute_only and (args.render_only or args.task not in ("flow_trajectory", "wavefield", "realizations")):
        parser.error("--compute-only needs F03, F04 or F07 without --render-only")
    out = args.out.resolve()
    if not out.is_relative_to(OUTPUTS) or out == OUTPUTS:
        parser.error(f"--out must be a dedicated directory below {OUTPUTS}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return execute(args, out)


def execute(args, out):
    paths = out / "manifests"
    need_audit = not (paths / "ASSET_AUDIT.json").is_file()
    if args.task == "audit" or need_audit:
        if args.render_only:
            raise ValueError("Render-only requires the completed input audit")
        audit(out)
    if args.task == "audit":
        return 0

    selected_seeds = tuple(dict.fromkeys(args.seed or NEW_SEEDS))
    status_path = out / "RUN_STATUS.json"
    status = existing(status_path, {"tasks": {}, "commands": []})
    status["commands"].append(shlex.join([sys.executable, "-m", "scripts.research_presentation_viz.run", *sys.argv[1:]]))
    manifest_path = paths / "FIGURE_MANIFEST.json"
    manifest = existing(manifest_path, {})
    numerical_path = paths / "NUMERICAL.json"
    numerical = existing(numerical_path, {})
    data = Data(out)
    tasks = TASKS if args.task == "all" else (args.task,)
    for task in tasks:
        if task == "verify":
            break
        if args.resume and not (args.render_only or args.compute_only):
            from .delivery import verify_files
            past = {n: row for n, row in manifest.items() if row["task"] == task}
            seed_match = task != "realizations" or all(row["seeds"][2:] == list(selected_seeds) for row in past.values())
            if status["tasks"].get(task, {}).get("status") == "COMPLETED" and past and seed_match and not verify_files(out, past):
                print(f"Verified existing {task}, skipping", flush=True)
                continue
        figures = Figures(data, out, device=args.device, render_only=args.render_only)
        figures.task = task
        figures.new_seeds = selected_seeds
        data.used.clear()
        data.verification.clear()
        status["tasks"][task] = {"status": "RUNNING"}
        write_json(status_path, status)
        print(f"Running {task}", flush=True)
        try:
            if args.compute_only:
                from .compute import flow_result, wave_result
                if task == "flow_trajectory":
                    flow_result(data, out, 42, args.device, trajectory=True)
                elif task == "wavefield":
                    wave_result(data, out, args.device)
                else:
                    for seed in figures.new_seeds:
                        flow_result(data, out, seed, args.device)
            else:
                with plot_context(figures.style):
                    getattr(figures, task)()
            status["tasks"][task] = {"status": "COMPUTED" if args.compute_only else "COMPLETED",
                                     "figures": list(figures.records)}
        except Exception as error:
            status["tasks"][task] = {"status": "BLOCKED", "error": f"{type(error).__name__}: {error}",
                                     "figures": list(figures.records)}
            traceback.print_exc()
        finally:
            numerical.update(data.verification)
            manifest.update(figures.records)
            write_json(manifest_path, manifest)
            write_json(numerical_path, numerical)
            write_json(status_path, status)
            write_json(paths / "INPUTS.json", {x["path"]: x for row in manifest.values() for x in row["inputs"]})
            write_json(paths / "COLOR_LIMITS.json", {key: row["color_limits"] for key, row in manifest.items()
                                                     if row.get("color_limits") is not None})
            print(f"{task}: {status['tasks'][task]['status']} · {len(figures.records)} figures", flush=True)
    if args.task in {"all", "verify"}:
        from .delivery import deliver
        deliver(out, manifest, status, numerical)
    return int(any(status["tasks"].get(task, {}).get("status") == "BLOCKED" for task in tasks))


if __name__ == "__main__":
    raise SystemExit(main())
