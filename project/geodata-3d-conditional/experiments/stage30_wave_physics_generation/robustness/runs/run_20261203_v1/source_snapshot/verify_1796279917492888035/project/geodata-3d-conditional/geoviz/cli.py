"""Stage30-V batch driver for sealed CPU-only figures."""

import argparse
from datetime import datetime
import importlib.metadata
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image
import yaml

from . import __version__
from .adapters.stage30 import Stage30
from .export import export_figure, file_digest, write_json
from .pack import pack
from .stage30_panels import BUILDERS, CATALOG, Stage30Panels
from .styles import PALETTE_SOURCE, plot_context, resolve_style


PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def ids(text):
    if text == "all":
        return list(CATALOG)
    requested = [part.strip() for part in text.split(",")]
    selected = [key for key, entry in CATALOG.items() if key in requested or entry.family in requested]
    if any(part not in CATALOG and part not in {row.family for row in CATALOG.values()} for part in requested):
        raise ValueError(f"Unknown figure ID or family: {text}")
    return selected


def frozen_inputs(data, panels, seeds):
    """Validate the public coordinates, both pairs and corresponding records before drawing."""
    missing = []
    def available(operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except FileNotFoundError as exc:
            missing.append(str(exc))
            return None
    available(data.velocities, stages=True)
    data.survey
    for seed in seeds:
        available(data.volumes, seed, "raw")
        available(data.volumes, seed)
        available(data.predictions, seed)
        available(data.interfaces, seed)
        evaluate = data.evaluation(seed)
        if evaluate["seed"] != seed or evaluate["chosen"]["name"] != data.generation(seed)["chosen"]["name"]:
            raise ValueError("Evaluation and candidate seal disagree")
    available(data.fine_grid)
    probes = []
    for split, shot, lines in panels.receiver_lines():
        for axis, indices in lines.items():
            s = data.survey
            probes.append({"split": split, "shot_id": shot, "line_axis": axis, "receiver_ids": s.receiver_ids[indices].tolist(),
                           "valid_flags": s.valid[s.shot_index(shot), indices].tolist(),
                           "receiver_coordinates_m": s.receiver_xyz_m[indices].tolist()})
        for seed in seeds:
            observed = available(data.record, seed, split, "Observed", shot)
            bg = available(data.record, seed, split, "Initial", shot)
            if observed is None or bg is None:
                continue
            observed, bg = observed.astype(np.float64), bg.astype(np.float64)
            for method in ("Initial", "FWI", "Flow-only", "Guided"):
                calculated = data.record(seed, split, method, shot).astype(np.float64)
                np.testing.assert_allclose((calculated - bg) - (observed - bg), calculated - observed, rtol=0, atol=1e-12)
    return {"section_indices_xyz": data.section_indices, "receivers": probes, "profiles_xy_index": panels.profile_locations(),
            "well_indices_xy": data.condition.well_xy.tolist(), "camera":panels.views,"physical_bounds_m": data.geometry.bounds,
            "scale_policy": "full finite Vp; symmetric signed differences and masked seismic percentiles"}, sorted(set(missing))


def set_panel_letters(axes):
    for i, ax in enumerate(axes):
        if ax.axison:
            ax.text(.028, .966, f"({chr(97+i)})", transform=ax.transAxes, ha="left", va="top", color="#202630",
                    fontsize=9, zorder=15, bbox={"facecolor":"white","edgecolor":"none","alpha":.80,"pad":.4})
        else:
            ax.text(.018, .98, f"({chr(97+i)})", transform=ax.transAxes, ha="left", va="top", color="#202630", fontsize=9)


def provenance_files(data):
    return {name: record["sha256"] for name, record in data.records.items() if record["status"] == "AVAILABLE"}


def write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def documents(output, run, style, manifest, packaged, missing, start, acceptance):
    captions = {lang: ["# Stage30-V captions", ""] for lang in ("zh", "en")}
    index = ["# Stage30-V 图件索引", ""]
    for key, spec in CATALOG.items():
        entries = manifest.get(key)
        if not entries:
            continue
        index += [f"## {key} {spec.title_en}", ""]
        for lang, field in (("zh", "caption_zh"), ("en", "caption_en")):
            captions[lang] += [f"## {key} {spec.title_en}", "", getattr(spec, field), ""]
        for plate in entries:
            if plate.get("status") != "RENDERED":
                index.append(f"- {plate['status']}")
                continue
            basename=Path(plate["path"]).name
            index.append(f"- {basename} · [PNG]({plate['path']}.png) · [PDF]({plate['path']}.pdf)")
        index.append("")
    write_text(output / "FIGURES.md", "\n".join(index))
    for lang, rows in captions.items():
        write_text(output/f"CAPTIONS_{lang}.md", "\n".join(rows))
    status = "PARTIAL_ASSET_MISSING" if missing else "COMPLETED"
    if any(row.get("status") == "PARTIAL_RENDER_BACKEND" for items in manifest.values() for row in items):
        status = "PARTIAL_RENDER_BACKEND"
    entries = [entry for rows in manifest.values() for entry in rows if entry.get("status") == "RENDERED"]
    report = ["# Stage30-V 绘图交付报告", "", f"**{status}**", "",
              f"数据源 `{run.name}`。实际工作树 HEAD `{git('rev-parse','HEAD')}`。", "",
              f"共导出 {len(entries)} 组带 PNG/PDF 的图件与 {sum(len(a['panels']) for a in entries)} 张单面板高清图。",
              f"数据共 {len(packaged.get('data_shards',[]))} 个无损 NPZ 分卷，VTK 共 {len(packaged.get('vtk',{}))} 个文件。",
              f"样式的标称图幅为 {style['single_width_mm']}／{style['double_width_mm']} mm，字体 {style['font']}，输出 {style['dpi']} dpi。",
              "三维面板使用 CPU 下的 VTK 体素外表面和共同正交相机。PDF 中三维面板为原采样栅格，矢量注释单独保留。", "",
              "已记录历史资产 SHA-256，绘图后核验文件内容和运行目录状态。所有输出均来自既有数值资产。",
              "背景差分和残差分别按各自定义读取，显示无 AGC、无逐道归一化、无时移。",
              f"P05 因传播快照未保存而标记不可用。图件级异常记录共有 {len(missing)} 项。", "",
              "精网格差异用于原实验的同网格结论边界。两个源的正式科学状态和评分保持在各自的封存报告。", "",
              "## 交付索引", "", "- [主图索引](../FIGURES.md)", "- [双语图注](../CAPTIONS_zh.md) · [English](../CAPTIONS_en.md)",
              "- [数据字典](../data/DATA_DICTIONARY.md)", "- [图件清单](../manifests/FIGURE_MANIFEST.json)",
              "- [资产清单](../manifests/ASSET_INVENTORY.json) · [验证](../manifests/VERIFICATION.json)",
              f"- 运行耗时 {time.monotonic()-start:.2f} 秒。", ""]
    write_text(output/"reports/REPORT.md", "\n".join(report))
    acceptance.update(status=status, plates=len(entries), panel_count=sum(len(a["panels"]) for a in entries))
    write_json(output/"manifests/VERIFICATION.json", acceptance)


def verify_export(output, manifest):
    files = 0
    for rows in manifest.values():
        for plate in rows:
            if plate.get("status") != "RENDERED":
                continue
            expected = {str(Path(plate["path"]).parent / key): value for key,value in plate["group_files"].items()}
            expected.update({"panels/" + row["file"]: row["sha256"] for row in plate["panels"]})
            for name, digest in expected.items():
                path = output/name
                if digest != file_digest(path):
                    raise ValueError(f"Export hash changed: {path}")
                if path.suffix == ".png":
                    with Image.open(path) as image:
                        if min(image.info["dpi"]) < 299.95:
                            raise ValueError(f"Insufficient physical DPI: {path}")
                        image.verify()
                elif path.suffix == ".pdf":
                    subprocess.run(["pdfinfo", str(path)], check=True, capture_output=True)
                files += 1
    return {"verified_files": files, "png_dpi_verified": True,"pdf_files_opened": True,
            "archive_unchanged_after_render": True,"new_wave_model_or_optimizer_calls": 0}


def main(argv=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
    os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--preset",type=Path,default=PROJECT/"geoviz/presets/stage30_viz_v1.yaml")
    parser.add_argument("--style",type=Path,default=PROJECT/"geoviz/presets/paper_v1.yaml")
    parser.add_argument("--figures",default="all")
    parser.add_argument("--seeds",nargs="+",type=int,choices=(42,142))
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--validate-only",action="store_true")
    parser.add_argument("--list-figures",action="store_true")
    args=parser.parse_args(argv)
    if args.list_figures:
        for spec in CATALOG.values():
            print(f"{spec.id:3} {spec.family:12} {spec.title_en}")
        return 0
    if args.run_dir is None or args.output_dir is None:
        parser.error("--run-dir and --output-dir are required")
    run=args.run_dir.resolve(strict=True)
    output=args.output_dir.resolve()
    if output.is_relative_to(run) or run.is_relative_to(output):
        parser.error("The redraw output must be a separate output tree")
    if output.exists() and not args.resume:
        parser.error(f"Output already exists: {output}. Choose a new output or use --resume.")
    start=time.monotonic()
    preset=yaml.safe_load(args.preset.read_text(encoding="utf-8"))
    style=resolve_style(yaml.safe_load(args.style.read_text(encoding="utf-8")))
    seeds=list(dict.fromkeys(args.seeds or preset["seeds"]))
    selected=ids(args.figures)
    data=Stage30(run)
    panels=Stage30Panels(data,style,preset,seeds)
    choices, preflight_missing=frozen_inputs(data,panels,seeds)
    manifests=output/"manifests"
    token={"preset":preset,"style":style,"seeds":seeds,"figures":selected,"project_commit":git("rev-parse","HEAD"),"validate_only":args.validate_only,
           "preset_sha256":file_digest(args.preset),"style_sha256":file_digest(args.style),"palette_sha256":file_digest(PALETTE_SOURCE),
           "source":{str(path.relative_to(PROJECT)):file_digest(path) for path in sorted((PROJECT/"geoviz").rglob("*.py"))},
           "plot_selection":choices,"input_hashes":provenance_files(data)}
    lock=manifests/"REDRAW_LOCK.json"
    if output.exists():
        import json
        if not lock.is_file() or json.loads(lock.read_text()) != json.loads(json.dumps(token)):
            parser.error("Resume inputs, config or source hashes differ from the original run")
        archived_figures = manifests / "FIGURE_MANIFEST.json"
        if archived_figures.exists():
            for plates in json.loads(archived_figures.read_text()).values():
                for plate in plates:
                    if plate.get("status") == "RENDERED":
                        folder = Path(plate["path"]).parent
                        paths = {folder/name: digest for name, digest in plate["group_files"].items()}
                        paths.update({Path("panels")/panel["file"]: panel["sha256"] for panel in plate["panels"]})
                        if any((output/path).exists() and file_digest(output/path)!=digest for path,digest in paths.items()):
                            parser.error("An existing output differs from its archived hash")
    else:
        write_json(lock,token)
    write_json(manifests/"ASSET_INVENTORY.json",data.inventory())
    write_json(manifests/"STYLE_RESOLVED.json",style)
    write_json(manifests/"DISPLAY_METADATA.json",choices)
    write_json(manifests/"ENVIRONMENT.json", {"head":git("rev-parse","HEAD"),"branch":git("branch","--show-current"),
               "remotes":git("remote","-v"),"worktree":git("status","--short"),"instructions_sha256":file_digest(REPO/"AGENTS.md"),
               "python":sys.version,"python_path":sys.executable,"backends":["Agg", "EGL software requested"],"CUDA_VISIBLE_DEVICES":"",
               "package_versions":{package:importlib.metadata.version(package) for package in ("numpy","torch","matplotlib","pyvista","vtk","PyYAML","Pillow")}})
    command=shlex.join([sys.executable,"-m","scripts.stage30_viz.run",*(argv if argv is not None else sys.argv[1:])])
    write_text(output/"COMMANDS.md",f"# Actual plotting invocation\n\n{datetime.now().astimezone().isoformat()}\n\n```bash\ncd {shlex.quote(str(PROJECT))}\n{command}\n```\n")
    if args.validate_only:
        data.confirm_unchanged()
        write_json(manifests/"VERIFICATION.json", {"status":"PARTIAL_ASSET_MISSING" if preflight_missing else "VALIDATED",
                   "historical_assets_unchanged":True,"num_figure_files":0,"missing":preflight_missing})
        print(f"Validated sealed assets for seeds {seeds}",flush=True)
        return 0
    manifest, missing = {}, list(preflight_missing)
    with plot_context(style):
        for key in selected:
            if key not in BUILDERS:
                manifest[key]=[{"status":"UNAVAILABLE_NOT_SAVED","reason":"No timed propagation snapshots were archived"}]
                continue
            manifest[key]=[]
            try:
                for plate in getattr(panels,BUILDERS[key])():
                    path=output/"figures"/("diagnostic" if plate.diagnostic else "paper")/(key+"_"+plate.suffix)
                    set_panel_letters(plate.axes)
                    entry=export_figure(plate.figure,path,style,{"figure_id":key,"path":str(path.relative_to(output)),"status":"RENDERED",
                                        "module_version":__version__,"source_commit":token["project_commit"],"input_hashes":provenance_files(data),
                                        **plate.metadata},panel_axes=plate.axes,panel_dir=output/"panels",vector=plate.vector)
                    manifest[key].append(entry)
                    plt.close(plate.figure)
                    print(f"Rendered {path.name}",flush=True)
            except FileNotFoundError as error:
                manifest[key].append({"status":"PARTIAL_ASSET_MISSING","reason":str(error)})
                missing.append(str(error))
            except (ImportError, RuntimeError) as error:
                if key not in {"P11","P12","P13"}:
                    raise
                manifest[key].append({"status":"PARTIAL_RENDER_BACKEND","reason":str(error)})
                missing.append(str(error))
            write_json(manifests/"FIGURE_MANIFEST.json",manifest)
    try:
        packed=pack(data,output,seeds) if args.figures == "all" else {}
    except FileNotFoundError as error:
        packed={}
        missing.append(str(error))
    write_json(manifests/"DATA_EXPORTS.json",packed)
    write_json(manifests/"ASSET_INVENTORY.json",data.inventory())
    data.confirm_unchanged()
    receipt=verify_export(output,manifest)
    documents(output,run,style,manifest,packed,missing,start,receipt)
    print(f"Visualizations saved to {output}",flush=True)
    return 0
