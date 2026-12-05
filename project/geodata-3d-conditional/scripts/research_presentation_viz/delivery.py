"""Deliver run documentation, integrity checks, and visual review sheets."""

from collections import Counter
from pathlib import Path
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geoviz.export import atomic, file_digest, write_json
from scripts.stage30.common import PROJECT, REPO, read_json

from .assets import PARENT, ROBUST, git

CAPTIONS = {
    "F01": ("历史 StructuralGeo 基准数据的五个原生地质体。构造名称取自各案例元数据。",
            "Five native models from the historical StructuralGeo benchmark, with event names taken from case metadata."),
    "F02": ("八口原井及公开地表约束。浅表已知岩性与井柱分开渲染，未知地下区域用透明框表示。",
            "Eight original boreholes and the public surface. Shallow known rock cells are shown separately from the wells."),
    "F03": ("封存 seed42 A 源在 32 步生成积分中的投影后状态。早期面板是中间状态解码。",
            "Post-projection states from the archived seed42 A source over 32 Flow steps. Early panels are intermediate-state decodes."),
    "F04": ("同一公开井和地表条件下的四个冻结 Flow 实现。仅初始噪声不同。",
            "Four frozen Flow realizations share the public borehole and surface conditions; only the source noise differs."),
    "F05": ("Stage30 正式岩性查表得到硬 Vp，覆盖层与侧向和底部扩展属于物理域。",
            "The Stage30 lithology lookup yields hard Vp. Cover, lateral and bottom extensions are part of the solver domain."),
    "F06": ("原 h 网格的真实震源与接收器位置。采集平面、高程基准和 PML 均沿用封存配置。",
            "Source and receiver positions on the original h grid, with the sealed acquisition elevation, datum and PML."),
    "F07": ("参考 Vp 的数值正演瞬时波场，采用 Deepwave 振幅单位和每组统一对称色标。h/3 图来自历史参考观测正演。",
            "Computed instantaneous scalar fields in the reference Vp, on a shared symmetric scale within each plate. The h/3 panels are archived observation forward fields."),
    "F08": ("每幅表示一次完整 Flow 求解的端点。Stage30 更新与后续 R1 的尝试、接受计数分别记录。",
            "Each model is the endpoint of a full Flow solve. Stage30 updates and R1 attempts and acceptances are recorded separately."),
    "F09": ("同源同条件的有效硬岩性比较。目标 raw 2 保留全部体素，界面线采用单连续区间的评价定义。",
            "Effective hard labels for co-registered models. All raw 2 voxels are retained. Interface lines use the single-interval evaluation definition."),
    "F10": ("同炮同接收线的带噪合成观测与 A、B30、R1 预测，采用正式 F 频带、有效道掩码及共享振幅标度。",
            "Noisy synthetic data and A, B30 and R1 predictions on the same receiver line, using the Stage30 F band, validity mask and shared amplitude scales."),
    "F11": ("独立连续 FWI 与离散岩性查表的 D-Flow 速度共用 m/s 标度。",
            "Independent continuous FWI and the D-Flow lithology lookup share the same Vp scale in m/s."),
    "F12": ("历史 Stage28 叠后合成观测、阻抗、候选与保留伪井，以及 A、D、Selected 端点。最终地震拟合较 A 退化。",
            "Historical Stage28 post-stack data, impedance, candidate and retained pseudo-wells and A, D and Selected endpoints. Final seismic agreement degrades relative to A."),
}

PAGES = [
    ("地质先验与条件生成", ["F01_geological_samples", "F02_conditions_3d", "F03_flow_trajectory_sections"],
     "左栏放历史地质样本，右上放 F02_conditions_3d_transparent.png，底部横排 F03_step00.png 至 F03_step32.png 五个主时间点。",
     "固定八口井和地表信息后，生成流逐步形成与条件一致的地质结构。"),
    ("从岩性到三维波场", ["F05_lithology_to_vp_3d", "F06_acquisition_3d", "F07_wavefield_h_overlay"],
     "上排放 F05_Truth_lithology.png、F05_Truth_Vp.png 及三维采集图，底部放四时刻波场与 Vp 叠加图。",
     "离散岩性经正式 Vp 码本映射，在封存的三维采集几何下计算声波传播。"),
    ("制导端点与留出炮响应", ["F08_guidance_trajectory_seed42_sections", "F09_seed42_presentation",
                              "F09_seed42_target_3d", "F10_seed42_heldout_shot01_presentation"],
     "顶部放 F09_seed42_Truth.png、F09_seed42_A.png、F09_seed42_R1.png。底部放留出炮 1 三列道集，目标层三维图或 F08 作为右侧补充。",
     "在固定原井和地表条件下，R1 改变了目标层几何，并降低留出炮的带内观测失配。"),
]


def outputs(out, record):
    group = out / "figures" / record["group"]
    yield from ((group / name, digest) for name, digest in record["group_files"].items())
    for key in ("panels", "pure_panels"):
        yield from ((out / "panels" / row["file"], row["sha256"]) for row in record.get(key, []))
    cameras = record.get("camera")
    for camera in cameras if isinstance(cameras, list) else ():
        if "panel" in camera:
            row = camera["panel"]
            yield out / "panels" / row["file"], row["sha256"]
    if "derived" in record:
        row = record["derived"]
        yield Path(row["file"]), row["sha256"]


def verify_files(out, manifest):
    failures, digests = {}, {}
    for name, row in manifest.items():
        for path, digest in outputs(out, row):
            if not path.is_file() or file_digest(path) != digest:
                failures[str(path)] = f"Missing or hash mismatch in {name}"
        for item in row["inputs"]:
            path = Path(item["path"])
            if path not in digests:
                digests[path] = file_digest(path) if path.is_file() else None
            if digests[path] != item["sha256"]:
                failures[str(path)] = f"Missing or changed input for {name}"
    return failures


def inspect_png(path):
    with Image.open(path) as raw:
        dpi = raw.info.get("dpi")
        shape = raw.size
        white = Image.new("RGBA", raw.size, "white")
        white.alpha_composite(raw.convert("RGBA"))
        gray = np.asarray(white.convert("L"))
    content = gray < 238
    yp, xp = np.nonzero(content)
    if not len(yp):
        return {"size": shape, "dpi": dpi, "issue": "empty"}
    edge = [int(xp.min()), int(yp.min()), int(shape[0]-1-xp.max()), int(shape[1]-1-yp.max())]
    return {"size": shape, "dpi": dpi, "nonwhite_margin_px": edge,
            "issue": "content touches raster boundary" if min(edge) < 2 else None}


def sheet(out, paths, stem, *, per_page=12, thumb=(422, 260)):
    rows = []
    font = ImageFont.truetype("DejaVuSans.ttf", size=15)
    title = ImageFont.truetype("DejaVuSans.ttf", size=19)
    for number, start in enumerate(range(0, len(paths), per_page), 1):
        batch = paths[start:start+per_page]
        cols = 3
        w, h = thumb[0] + 20, thumb[1] + 46
        canvas = Image.new("RGB", (cols*w+20, ((len(batch)+cols-1)//cols)*h+54), "#eef1f4")
        draw = ImageDraw.Draw(canvas)
        draw.text((15,12), f"{stem.replace('_',' ').title()}  /  {number:02d}", font=title, fill="#293b4d")
        for i, path in enumerate(batch):
            left, top = 10+(i%cols)*w, 44+(i//cols)*h
            draw.rounded_rectangle((left,top,left+w-10,top+h-10), radius=6, fill="white")
            with Image.open(path) as raw:
                img = raw.convert("RGBA")
                img.thumbnail(thumb, Image.Resampling.LANCZOS)
                canvas.paste(img, (left+(w-10-img.width)//2,top+(thumb[1]-img.height)//2), img)
            draw.multiline_text((left+10,top+thumb[1]+2), "\n".join(textwrap.wrap(path.name, width=thumb[0]//9)),
                                font=font, fill="#2b3945", spacing=1)
        result = out / "contact_sheets" / f"{stem}_{number:02}.jpg"
        atomic(result, lambda p: canvas.save(p, quality=91, optimize=True))
        rows.append({"path": str(result.relative_to(out)), "items": [str(p.relative_to(out)) for p in batch],
                     "sha256": file_digest(result)})
    return rows


def textfile(out, name, content):
    atomic(out / name, lambda p: p.write_text(content.rstrip()+"\n", encoding="utf-8"))


def deliver(out, manifest, status, numerical):
    audit = read_json(out / "manifests/ASSET_AUDIT.json")
    env = read_json(out / "manifests/ENVIRONMENT.json")
    pngs = [out / "figures" / row["group"] / (name+".png") for name, row in sorted(manifest.items())]
    panels = sorted((out / "panels").glob("*.png"))
    png_checks = {str(path.relative_to(out)): inspect_png(path) for path in [*pngs, *panels] if path.exists()}
    pdf_bad = []
    for path, _ in {item for row in manifest.values() for item in outputs(out, row)}:
        if path.suffix == ".pdf" and path.exists() and not path.read_bytes().startswith(b"%PDF-"):
            pdf_bad.append(str(path))
    sheets = sheet(out, [p for p in pngs if p.exists()], "figures")
    panels_sheets = sheet(out, panels, "panels", per_page=18, thumb=(330, 190))
    failures = verify_files(out, manifest)
    review_path = out / "manifests/VISUAL_REVIEW.json"
    review = read_json(review_path) if review_path.exists() else {"status": "PENDING", "sheets_reviewed": []}
    code_files = sorted((PROJECT / "scripts/research_presentation_viz").glob("*.py"))
    code_files += [PROJECT / name for name in ("guidance/dflow.py","scripts/stage30/flow.py","scripts/stage30/wave.py")]
    source = {"base_commit": git("rev-parse","HEAD"), "working_tree": git("status","--short"),
              "files": {str(p.relative_to(REPO)):file_digest(p) for p in code_files}}
    write_json(out / "manifests/CODE_VERSION.json", source)
    write_json(out / "manifests/VERIFICATION.json", {
        "verified_file_hashes": not failures, "file_failures": failures, "png_inspection": png_checks,
        "pdf_signature_failures": pdf_bad, "figure_count": len(pngs), "panel_count": len(panels),
        "contact_sheets": sheets, "panel_sheets": panels_sheets, "visual_review": review, "numeric": numerical,
    })

    blocks = {k: v for k,v in status["tasks"].items() if v["status"] == "BLOCKED"}
    counts = Counter(row["status"] for row in audit["assets"])
    rows = ["# 图件索引", "", "| 图件 | PNG / PDF | 来源或口径 |", "|---|---|---|"]
    for name, row in sorted(manifest.items()):
        folder = f"figures/{row['group']}"
        links = ", ".join(f"[{Path(file).suffix[1:].upper()}]({folder}/{file})" for file in row["group_files"])
        rows.append(f"| {name} | {links} | {CAPTIONS[name[:3]][0]} |")
    rows += ["", f"独立素材共 {len(panels)} 个，见 `panels/` 及 `contact_sheets/panels_*.jpg`。",
             "逐图和逐素材身份见 manifests/FIGURE_MANIFEST.json。"]
    textfile(out, "FIGURES.md", "\n".join(rows))

    for column, language in enumerate(("zh","en")):
        captions = ["# 图注" if column == 0 else "# Captions", ""]
        for key in CAPTIONS:
            selected = [name for name in sorted(manifest) if name.startswith(key)]
            if selected:
                captions.extend([f"## {key}", "", CAPTIONS[key][column], "", ", ".join(f"`{name}`" for name in selected), ""])
        textfile(out, f"CAPTIONS_{language}.md", "\n".join(captions))

    slides = ["# 三页科研汇报", ""]
    for i,(title,names,layout,caption) in enumerate(PAGES,1):
        slides.extend([f"## {i} · {title}","",layout,"",f"图注　{caption}",""])
        for n in names:
            if n in manifest:
                slides.append(f"- [{n}](figures/{manifest[n]['group']}/{n}.png)")
        slides.append("")
    textfile(out,"PRESENTATION_GUIDE.md","\n".join(slides))

    command_lines = ["# 复现命令", "", "在 LabRS 登录后执行。新 `--out` 必须位于独立展示实验目录。", "", "```bash",
                     f"cd {PROJECT}", "export MPLBACKEND=Agg OMP_NUM_THREADS=4",
                     f"{env['executable']} -m scripts.research_presentation_viz.run --task all --resume --out {out}",
                     f"{env['executable']} -m scripts.research_presentation_viz.run --task all --out {out.parent / 'run_20261205_v2'}",
                     f"{env['executable']} -m scripts.research_presentation_viz.run --task flow_trajectory --render-only --out {out}",
                     f"{env['executable']} -m scripts.research_presentation_viz.run --task wavefield --compute-only --out {out}",
                     f"{env['executable']} -m scripts.research_presentation_viz.run --task verify --out {out}", "```",
                     "", "本次运行实际命令按 RUN_STATUS.json 记录。", "", "```bash", *status["commands"], "```"]
    textfile(out,"COMMANDS.md","\n".join(command_lines))

    missing = ["# 缺失、身份限制与未完成项", "",
               "- Stage30 非最终选中的中间候选和 R1 代表候选缺少逐文件历史哈希时保留 SAVED_UNVERIFIED。",
               "- 原 h 网格 R1 留出炮来自历史 R1 评价导出。训练炮同时有模型封印预测可核对，原 A/B30 留出炮可与 Stage30 独立记录核对。",
               "- F01 使用五个历史基准真值，训练集成员身份无可用注册依据。",
               "- R2 正式优化仍是 PARTIAL_RESOURCE_LIMIT。其历史 h/3 参考波场可单独用于展示。",
               "- Stage28 Strength 的历史缺失项沿用原 MISSING_ASSETS.md。F12 使用 Stage28 Selective 主案例。"]
    missing.extend(f"- {k}。{v['error'].splitlines()[0]}" for k,v in blocks.items())
    missing.extend(f"- {row['status']} · {row['path']}" for row in audit["assets"] if row["status"] in {"BLOCKED","MISSING"})
    textfile(out,"MISSING_ASSETS.md","\n".join(missing))
    docs = [
        "# 三维地质 Flow 科研展示图件", "",
        f"LabRS 原检出 `{env['branch']} {source['base_commit']}`。正式 Stage30 和 Stage30-R 的输入分别来自",
        f"`{PARENT}` 与 `{ROBUST}`。代码改动及 SHA-256 见 [CODE_VERSION.json](manifests/CODE_VERSION.json)。",
        "",
        f"资产审计核对 {len(audit['assets'])} 个文件。"+ "，".join(f"{k} {v}" for k,v in sorted(counts.items()))+"。",
        f"本次生成 {len(pngs)} 张组合图及 {len(panels)} 份独立 PNG。图面检查与图件完整性见 [VERIFICATION.json](manifests/VERIFICATION.json)。",
        "", "## 正式数据与新增计算", "",
        "F01、F02、F05、F06、F08、F09、F10、F11、F12 和 F07 h/3 直接使用历史资产或确定性派生。"
        "F03 记录封存 seed42 源的真实投影积分，F04 添加 2026、2027 的普通无梯度推理，F07 h 捕获原参考速度的 shot 0。",
        "F03 和 F04 使用正式 EMA、等距 32 步 fixed Euler 和逐步硬投影。"
        "F07 保持原 8 阶声波求解、61 m 量级网格、16 格 PML、8 s 记录时长、原注入时延和位置。",
        "", "| 运行 | 墙钟秒 | 峰值 allocated GiB | 峰值 reserved GiB |", "|---|---:|---:|---:|",
    ]
    for name in ("flow_trajectory","realization_seed2026","realization_seed2027","wavefield_h"):
        if name not in numerical:
            continue
        r = numerical[name]["resources"]
        docs.append(f"| {name} | {r['elapsed_s']:.2f} | {r['peak_allocated_bytes']/2**30:.2f} | {r['peak_reserved_bytes']/2**30:.2f} |")
    if row := numerical.get("flow_trajectory"):
        docs.extend(["", f"F03 endpoint 最大绝对差 {row['endpoint_error']['max_abs']:.6g}，相对 L2 "
                         f"{row['endpoint_error']['relative_l2']:.6g}，raw/effective 同时一致 "
                         f"{100*min(row['label_agreement'].values()):.2f}%。EMA 验证哈希 {row['model_state_after']}。"])
    if row := numerical.get("wavefield_h"):
        docs.extend(["",f"F07 回调道集与同配置无回调比较最大绝对差 {row['callback_vs_no_callback']['max_abs']:.6g}，"
                        f"相对 L2 {row['callback_vs_no_callback']['relative_l2']:.6g}。"
                        f"与封存 clean 比较最大绝对差 {row['callback_vs_archived_clean']['max_abs']:.6g}，"
                        f"相对 L2 {row['callback_vs_archived_clean']['relative_l2']:.6g}。"])
    docs.extend(["", "## 地质和地震展示指标", "",
                 "| seed | 阶段 | U 内 mIoU | raw 2 IoU | 留出炮组正式 F 失配 r |",
                 "|---|---|---:|---:|---:|"])
    evaluated = read_json(ROBUST/"evaluation/R1.json")
    for seed in ("42","142"):
        for arm in ("A","B30","R1"):
            m = evaluated["geology"]["effective"][seed]["models"][arm]
            dec = evaluated["physical"][seed]["heldout"][arm]["r"]
            docs.append(f"| {seed} | {arm} | {m['miou']:.4f} | {m['target_iou']:.4f} | {dec:.4f} |")
    docs.extend(["", "单炮 F10 相对 L2 的分母为同炮带内带噪观测振幅范数，正式评价的 r 使用背景增量能量为分母。",
                 "", "| 单炮 | A | B30 | R1 |", "|---|---:|---:|---:|"])
    for key, row in numerical.items():
        if key.startswith("F10") and "full_shot_relative_l2_vs_noisy_F" in row:
            r = row["full_shot_relative_l2_vs_noisy_F"]
            docs.append(f"| {key} | {r['A']:.5f} | {r['B30']:.5f} | {r['R1']:.5f} |")
    test_log = out / "logs/tests.log"
    if test_log.is_file():
        report = next((line for line in reversed(test_log.read_text(encoding="utf-8").splitlines())
                       if " passed" in line), None)
        if report:
            docs.extend(["", f"现有回归测试结果为 `{report}`。详见 [tests.log](logs/tests.log)。"])
    docs.extend(["", "Stage28 名义前端阻抗更新的观测相对 L2 从 1.8493 到 1.1396。最终 A、D、Selected 的相对 L2 为 "
                 "1.8493、4.0067、3.0979，保留了端点退化结果。F11 展示两种速度参数化的差别。",
                 "", "## 交付", "",
                 "- [图件索引](FIGURES.md)、[三页选图](PRESENTATION_GUIDE.md)、[运行命令](COMMANDS.md)",
                 "- [缺失资产](MISSING_ASSETS.md)、[科学和图件核验](manifests/VERIFICATION.json)",
                 "- Git 建议纳入新脚本、三处既有 API 扩展、小型报告、协议及少量代表 PNG。"
                 "完整数值派生、快照、高分辨率全集与日志留在 LabRS。"])
    textfile(out,"REPORT_zh.md","\n".join(docs))
    textfile(out,"README.md",f"# Research presentation run\n\n{out.name}\n\n"
             "[中文报告](REPORT_zh.md) · [图件目录](FIGURES.md) · [复现命令](COMMANDS.md)\n")
    print(f"Verified {len(pngs)} figure groups, {len(panels)} panels, {len(failures)} hash failures", flush=True)
