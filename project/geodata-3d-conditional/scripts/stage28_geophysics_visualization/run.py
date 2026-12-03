"""Run the read-only Stage28 geophysical retrospective on CPU."""
import argparse
import logging
import os
from pathlib import Path
import platform
import shlex
import sys
from time import monotonic
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
import numpy as np
import scipy
import torch

from scripts.stage21.common import file_hash, git_snapshot, read_json, write_json
from scripts.stage26.common import utc
from scripts.stage28_geophysics_visualization import audit, evaluate, plot, report, test_offline
from scripts.stage28_geophysics_visualization.common import DESTINATION, EXPERIMENTS, REPO, require


def guard(out):
    def protect(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(args[0])).resolve()
            writing = isinstance(args[2], int) and args[2] & (
                os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            if p.suffix == ".ckpt":
                raise PermissionError(f"Offline evaluation cannot open a model checkpoint: {p}")
            if writing and p.is_relative_to(EXPERIMENTS) and not p.is_relative_to(out):
                raise PermissionError(f"Historical experiment files are read-only: {p}")
        if event in ("os.rename", "os.remove", "os.rmdir"):
            for arg in args[:2] if event == "os.rename" else args[:1]:
                if not isinstance(arg, (str, bytes, os.PathLike)):
                    continue
                p = Path(os.fsdecode(arg)).resolve()
                if p.is_relative_to(EXPERIMENTS) and not p.is_relative_to(out):
                    raise PermissionError(f"Historical experiment files are read-only: {p}")
    sys.addaudithook(protect)


def descriptive_content(case, metadata, strength):
    return {
        "purpose": "Stage28 saved-only evaluation with deterministic acoustic forward",
        "main_geometry": case.geometry,
        "observation_config": metadata["configs"]["observation_config.json"],
        "inversion_config": metadata["configs"]["inversion_config.json"],
        "codebook": metadata["configs"]["acoustic_codebook.json"],
        "selection_log_gap_fraction": metadata["protocol"]["stable_log_impedance_gap_fraction"],
        "original_seed": metadata["protocol"]["seed"], "new_seeds": 0,
        "new_flow_predictions": 0, "new_inversions": 0, "checkpoint_loads": 0,
        "property_domains": {k: int(v.sum()) for k, v in case.regions.items()},
        "relative_trace_norm_floor": "64 * float64 eps * max(1, maximum observed trace L2)",
        "time_windows": [list(map(float, (t[0], t[-1]))) for t in np.array_split(case.time, 4)],
        "truth_usage": "reference properties, immutable observation replay check, evaluation masks and figures",
        "strength_cases": list(strength["cases"]),
        "strength_raw9": "only Laccolith inherits target and cap definitions",
        "output_units": "CSV SI, plots MRayl / km/s / g/cm^3 and TWT ms",
    }


def run(out, resume):
    if out.parent != DESTINATION or not out.name.startswith("run_"):
        raise ValueError(f"Choose a new run directory directly under {DESTINATION}")
    receipts = out / "EXECUTION.json"
    reuse_main_figures = False
    if resume:
        require(receipts.is_file(), "Cannot resume a run without an execution receipt")
        state = read_json(receipts)
        require(state["status"] in ("running", "failed") and state["entry_point"] == Path(__file__).name,
                "Resume only an interrupted or failed run created by this entry point")
        previous = state["attempts"][-1]
        previous.setdefault("status", "interrupted")
        reuse_main_figures = previous.get("phase") == "strength_render"
    else:
        out.mkdir(parents=True)
        state = {"entry_point": Path(__file__).name, "attempts": []}

    guard(out)
    (out / "logs").mkdir(exist_ok=True)
    number = len(state["attempts"]) + 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "logs" / f"run_{number:02}.log")])
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    command = shlex.join([sys.executable, "-u", *sys.argv])
    start = monotonic()
    attempt = dict(started_at_utc=utc(), command=command, cwd=str(Path.cwd()), number=number)
    state["attempts"].append(attempt)
    state["status"] = "running"
    write_json(receipts, state)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    a = audit.Audit()
    try:
        logging.info("Auditing registered Stage25/26/28 and Strength assets")
        case, metadata = audit.load_main(a)
        strength_cases, strength = audit.load_strength(a, case, metadata)
        audit.write_audit(out, a)
        write_json(out / "INPUTS.json", dict(
            main=case.provenance, original_observation=metadata["freeze"]["observation"],
            original_conditions=metadata["freeze"]["original_conditions"],
            strength={k: v.provenance for k, v in strength_cases.items()},
            historical_operator_sha256={p: v for p, v in metadata["protocol"]["source_sha256"].items()
                                        if p.endswith(("guidance/seismic.py", "guidance/seismic_inversion.py"))},
        ))
        versions = dict(python=sys.version, torch=torch.__version__, scipy=scipy.__version__,
                        numpy=np.__version__, matplotlib=matplotlib.__version__,
                        host=platform.node(), platform=platform.platform(), torch_threads=torch.get_num_threads())
        source = {str(p.relative_to(REPO)): file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
        git = git_snapshot()
        protocol = descriptive_content(case, metadata, strength)
        write_json(out / "PROTOCOL.json", {**protocol, "git": git, "source_sha256": source, "environment": versions})
        strength_out = out / "strength"
        write_json(strength_out / "STRENGTH_STATUS.json", strength)

        logging.info("Evaluating Laccolith and Strength front ends")
        tolerance = metadata["protocol"]["stable_log_impedance_gap_fraction"]
        with torch.inference_mode():
            result = evaluate.evaluate(case, out, tolerance)
            regression = evaluate.historical_regression(case, result, metadata, a)
            test_offline.verify_before_plot(case, result, a, metadata["configs"]["acoustic_codebook.json"], out)
            strength_results = {name: evaluate.evaluate(c, strength_out / name, strength["protocol"]["old_rule"]["distance_fraction"])
                                for name, c in strength_cases.items()}
        verification = dict(checks=a.checks, historical_regression=regression,
                            saved_seismic_replay_max_abs=result.saved_replay,
                            strength_saved_seismic_replay_max_abs={k: e.saved_replay for k, e in strength_results.items()},
                            completed_pre_plot_at_utc=utc())
        write_json(out / "VERIFICATION.json", verification)
        audit.write_audit(out, a)
        logging.info("Regression and pre-render tests passed")
        if reuse_main_figures:
            main_figures = read_json(out / "figures" / "PLOT_MANIFEST.json")["entries"]
            require(all((out / rel).is_file() for item in main_figures.values() for rel in item["files"]),
                    "Cannot resume at Strength rendering with incomplete main figures")
            logging.info("Retaining complete main figures from the preceding attempt")
            attempt["retained_main_figures_from_attempt"] = number - 1
        else:
            logging.info("Rendering primary figures")
            main_figures = plot.make_main_figures(out, case, result)
        attempt["phase"] = "strength_render"
        write_json(receipts, state)
        logging.info("Rendering Strength front-end figures")
        strength_figures = {k: plot.make_strength_figures(strength_out / k, c, strength_results[k])
                            for k, c in strength_cases.items()}
        report.strength_report(strength_out, strength_results, strength)
        elapsed = monotonic() - start
        report.write_report(out, case, result, metadata, strength, {"audit": a.entries}, command, elapsed)
        attempt.update(status="completed", finished_at_utc=utc(), elapsed_seconds=elapsed)
        state["status"] = "completed"
        commands = ["# LabRS 运行记录", "", f"工作目录 `{Path.cwd()}`。", "",
                    f"原始仓库提交 `{git['head']}`。新增脚本 SHA-256 见 PROTOCOL.json。", "",
                    "运行命令与执行结果", ""]
        for item in state["attempts"]:
            commands.extend([f"- `{item['command']}`", f"- 状态 {item.get('status', 'interrupted')}，"
                             f"起始 {item['started_at_utc']}，耗时 {item.get('elapsed_seconds', 0):.2f} 秒。"])
            if "error" in item:
                commands.append(f"- 故障 `{item['error']}`。后续记录保留复跑信息。")
        commands.extend(["", f"CPU 线程 {versions['torch_threads']}。PyTorch {versions['torch']}，"
                         f"NumPy {versions['numpy']}，SciPy {versions['scipy']}，Matplotlib {versions['matplotlib']}。"])
        (out / "COMMANDS.md").write_text("\n".join(commands) + "\n", encoding="utf-8")
        write_json(receipts, state)
        manifest = {str(p.relative_to(out)): dict(sha256=file_hash(p), bytes=p.stat().st_size)
                    for p in sorted(out.rglob("*")) if p.is_file() and "logs" not in p.relative_to(out).parts
                    and p.name != "MANIFEST.json"}
        write_json(out / "MANIFEST.json", dict(files=manifest, figure_groups=len(main_figures),
                   strength_figure_groups={k: len(v) for k, v in strength_figures.items()}))
        logging.info("Completed %s in %.1fs", out, monotonic() - start)
    except (Exception, KeyboardInterrupt) as exc:
        attempt.update(status="failed", finished_at_utc=utc(), elapsed_seconds=monotonic()-start,
                       error=f"{type(exc).__name__}: {exc}")
        state["status"] = "failed"
        write_json(receipts, state)
        audit.write_audit(out, a)
        logging.error(traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new stage28_geophysics_visualization run directory")
    parser.add_argument("--resume", action="store_true", help="retry an incomplete run and keep attempt logs")
    args = parser.parse_args()
    run(args.out.resolve(), args.resume)


if __name__ == "__main__":
    main()
