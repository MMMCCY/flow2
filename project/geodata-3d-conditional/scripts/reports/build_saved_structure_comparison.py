"""Redraw sealed Stage23 and Stage25 structural comparisons from saved XYZ labels."""
import argparse
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

from scripts.reports.build_stage23_conference_figures import R23, csv_rows, load_inputs, protect
from scripts.stage21.common import PROJECT, file_hash, git_snapshot, read_json, verify_tensor, write_csv, write_json
from scripts.stage23.evaluate import sealed_prediction
from scripts.stage24.plot import standard
from scripts.stage25.evaluate import surface_distance
from scripts.stage26.common import OLD, STANDARD, check_condition

TITLES = ["Ground truth", "Original wells + surface", "Original + proxy-derived pseudo-wells"]
BG = "#F3F5F7"
INK = "#172638"
FAINT = "#536275"
ACCENT = "#087D79"
PALE = "#DCE5E8"


def grid(bounds, y):
    low, high = np.asarray(bounds, dtype=float).T
    spacing = (high - low) / 63
    assert (spacing > 0).all()
    return dict(bounds=np.asarray(bounds).tolist(), spacing_m=spacing.tolist(), axis="Y",
                index=y, position_m=float(low[1] + y * spacing[1]), axes="XYZ with Z up")


def draw(out, approved, case, volumes, camera, keep, spec, rows, title, subtitle, footnote, wells=None, extra=None):
    out_panels = out / "panels" / case
    out_panels.mkdir(parents=True)
    cams = approved.CONFIG["cameras"]
    approved.namespace["TITLES"] = TITLES
    colors = approved.namespace["LABEL_COLORS"]
    imgs, checks = [], []
    for j, v in enumerate(volumes):
        assert v.shape == (64,)*3 and np.isfinite(v).all() and np.equal(v, np.rint(v)).all()
        assert v.min() >= -1 and v.max() <= 13
        pixels, check = approved.render(v, keep, cams[camera], wells)
        Image.fromarray(pixels).save(out_panels / f"panel_{j+1}.png")
        imgs.append(pixels)
        checks.append(check)
    y = spec["index"]
    low, high = np.asarray(spec["bounds"], dtype=float).T
    spacing = np.asarray(spec["spacing_m"])
    lo, hi = (low - spacing/2)/1000, (high + spacing/2)/1000
    extent = (lo[0], hi[0], lo[2], hi[2])
    cmap = ListedColormap([colors[i] for i in range(-1, 14)])
    norm = BoundaryNorm(np.arange(-1.5, 14), 15)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.labelcolor": FAINT, "xtick.color": FAINT, "ytick.color": FAINT})
    fig = plt.figure(figsize=(13.1, 10.0), facecolor="white")
    fig.text(.07, .967, title, fontsize=24, weight="bold", color=INK, va="top")
    fig.text(.07, .924, subtitle, fontsize=11, color=FAINT, va="top")
    axs = fig.add_gridspec(2, 3, left=.075, right=.965, top=.853, bottom=.290, wspace=.08, hspace=.055,
                           height_ratios=(1.12, 1.0))
    fig.text(.045, .716, "3D VIEW", rotation=90, va="center", fontsize=9, weight="bold", color=FAINT)
    fig.text(.045, .395, "X–Z SECTION", rotation=90, va="center", fontsize=9, weight="bold", color=FAINT)
    for j, (im, v, method) in enumerate(zip(imgs, volumes, TITLES)):
        ax = fig.add_subplot(axs[0, j])
        ax.imshow(im, interpolation="antialiased")
        ax.set_axis_off()
        ax.set_title(method, fontsize=10, weight="bold", loc="center", color=INK, pad=10)
        ax = fig.add_subplot(axs[1, j])
        ax.imshow(v[:, y, :].T, origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_aspect("equal")
        ax.set_xlabel("X (km)", fontsize=9)
        if j == 0:
            ax.set_ylabel("Z (km, upward)", fontsize=9)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.tick_params(labelsize=8, length=2)
        for spine in ax.spines.values():
            spine.set_color("#BCC6CD")
    used = sorted({int(i) for v in volumes for i in np.unique(v[:, y])})
    handles = [Patch(facecolor=colors[i], edgecolor="#8995A0", linewidth=.4, label=("Air" if i == -1 else str(i))) for i in used]
    fig.legend(handles=handles, title="Lithology (raw label)", ncol=len(handles), fontsize=9, title_fontsize=9,
               loc="center", bbox_to_anchor=(.52, .222), frameon=False, handlelength=1.0)
    evidence = fig.add_axes([.07, .073, .895, .107], facecolor=BG)
    for spine in evidence.spines.values():
        spine.set_visible(False)
    evidence.set_xticks([])
    evidence.set_yticks([])
    evidence.text(.018, .83, "Target recovered in the common domain outside added wells", color=INK, weight="bold", fontsize=10)
    for j, (row, label) in enumerate(zip(rows, ("Original", "Copy only", "Pseudo-well Flow"))):
        x0 = .02 + j*.325
        hits, n = row["hits"], row["reference"]
        evidence.text(x0, .52, label, fontsize=9, color=FAINT)
        evidence.text(x0+.286, .52, f"{hits:,} / {n:,}", ha="right", fontsize=10, weight="bold", color=INK)
        evidence.barh(.35, .286, height=.08, left=x0, color=PALE)
        evidence.barh(.35, .286*hits/n, height=.08, left=x0, color=ACCENT)
    evidence.text(.018, .093, extra or f"Specified target object in {case}.", fontsize=9, color=FAINT)
    evidence.set(xlim=(0, 1), ylim=(0, 1))
    fig.text(.07, .039, footnote, fontsize=9, color=FAINT)
    for suffix in ("png", "pdf"):
        fig.savefig(out/f"{case}.{suffix}", dpi=250, facecolor="white")
    plt.close(fig)
    return checks


def three_rows(source, keys, expected, case):
    table = {r["arm"]: r for r in csv_rows(source)}
    result = []
    for arm, n in zip(keys, expected):
        row = table[arm]
        assert int(row["tp"]) == n
        result.append(dict(case=case, arm=arm, hits=n, reference=int(row["voxels"]),
                           domain=row["subset"], source=str(source.relative_to(PROJECT))))
    return result


def build(out):
    protect()
    out.mkdir(parents=True)
    approved = standard()
    a23, _, _, _, assets23, hashes23 = load_inputs()
    keys23 = ("truth", "A_9", "FLOW_STAGE23")
    e23 = read_json(R23/"EVALUATION_INPUTS.json")
    subset = verify_tensor(e23["common_object1_subset"]).numpy().squeeze()
    assert subset.dtype == bool and int(subset.sum()) == 510 and (a23["truth"][subset] == 9).all()
    r23 = three_rows(R23/"object1_common_outside.csv", ("A_9", "COPY_ONLY_STAGE23", "FLOW_STAGE23"), (0, 0, 144), "stage23")
    for row in r23:
        assert int(((a23[row["arm"]] == 9) & subset).sum()) == row["hits"]
    g23 = PROJECT/"experiments/full_structuralgeo_benchmark/cases/fullgeo_case03/manifest.json"
    s23 = grid(read_json(g23)["bounds"], 32)
    s23["section_source"] = "reports/pseudo_well_three_case_summary_v1/CAPTIONS.md, fixed Y=32"
    checks23 = draw(
        out, approved, "stage23_structure", [a23[k] for k in keys23], "geology",
        approved.cutaway_mask((64, 64, 64), .52), s23, r23, "Stage23  |  Layer geometry and target extent",
        f"Full geological case 03  •  Approved cutaway and fixed Y=32 ({s23['position_m']/1000:.3f} km)",
        "Synthetic property proxy with known Gaussian blur and no added noise.  •  One case, seed 42.",
        extra="Object 1 had no original well hits. Copy only inserts pseudo-well labels into the original prediction.",
    )
    e25 = read_json(OLD/"EVALUATION.json")
    assert e25["status"] == "completed"
    er25 = read_json(OLD/"evaluation_registry.json")
    a25 = {"truth": verify_tensor(er25["truth"]).numpy()[0, 0]}
    assets25 = {"truth": er25["truth"]}
    conditions25 = {}
    for arm in ("A", "C"):
        root = OLD/"arms"/arm
        receipt, prediction = sealed_prediction(root/"predictions/seed42")
        assert receipt["prediction"] == e25["samples"][arm]
        cond = check_condition(read_json(root/"inference_registry.json")["conditions"])
        assert not ((prediction != cond["values"]) & cond["mask"]).any()
        conditions25[arm] = cond
        a25[arm] = prediction.numpy()[0, 0]
        assets25[arm] = receipt["prediction"]
    r25 = three_rows(OLD/"outside_added_wells.csv", ("A", "COPY_ONLY", "C"), (446, 446, 1661), "stage25")
    added = (conditions25["C"]["mask"] & ~conditions25["A"]["mask"]).numpy()[0, 0]
    subset25 = (a25["truth"] == 9) & verify_tensor(er25["domains"]["E_original_free"]["mask"]).numpy()[0, 0] & ~added
    assert int(subset25.sum()) == 1933
    for row in r25:
        label = "A" if row["arm"] == "COPY_ONLY" else row["arm"]
        assert int(((a25[label] == 9) & subset25).sum()) == row["hits"]
    shape = {r["arm"]: r for r in csv_rows(OLD/"shape_metrics.csv")}
    g25 = OLD/"GEOMETRY.json"
    geometry = read_json(g25)
    s25 = grid(geometry["bounds"], geometry["section"]["index"])
    s25["section_source"] = "Stage25 GEOMETRY.json"
    assert np.allclose(s25["spacing_m"], geometry["spacing_m"])
    for arm in ("A", "C"):
        predicted = a25[arm] == 9
        target = a25["truth"] == 9
        assert np.isclose(predicted.sum()/target.sum(), float(shape[arm]["volume_ratio"]))
        assert np.isclose(surface_distance(predicted, target, s25["spacing_m"]), float(shape[arm]["assd_m"]))
    checks25 = draw(
        out, approved, "stage25_laccolith", [a25[k] for k in ("truth", "A", "C")], "target",
        np.ones((64,)*3, bool), s25, r25, "Stage25  |  Laccolith cap and feeder",
        f"All raw 9 components and original wells  •  Fixed Y=26 ({s25['position_m']/1000:.3f} km)",
        "Synthetic property proxy with known Gaussian blur and no added noise.  •  One case, seed 42.",
        wells=read_json(OLD/"layout.json")["original_wells"],
        extra=(f"Full target volume / reference   {float(shape['A']['volume_ratio']):.3f} → {float(shape['C']['volume_ratio']):.3f}"
               f"       Mean bidirectional boundary distance   {float(shape['A']['assd_m']):.1f} → {float(shape['C']['assd_m']):.1f} m"),
    )
    write_csv(out/"figure_data.csv", r23+r25)
    write_csv(out/"stage25_shape_data.csv", [shape[k] for k in ("A", "C")])
    write_json(out/"SOURCES.json", {
        "git": git_snapshot(), "script_sha256": file_hash(Path(__file__).resolve()),
        "standard": "geology_approved_v1", "standard_manifest_sha256": file_hash(STANDARD/"MANIFEST.json"),
        "cameras": approved.CONFIG["cameras"], "model_forward_calls": 0, "inversions": 0,
        "stage23": dict(path=str(R23), assets=assets23, section=s23, subset=e23["common_object1_subset"],
                        input_file_sha256=hashes23, geometry_sha256=file_hash(g23), render_checks=checks23),
        "stage25": dict(path=str(OLD), assets=assets25, section=s25, render_checks=checks25,
                        file_sha256={p: file_hash(OLD/p) for p in ("GEOMETRY.json", "EVALUATION.json", "evaluation_registry.json",
                                                                   "outside_added_wells.csv", "shape_metrics.csv", "layout.json")}),
        "fallbacks": [],
    })
    (out/"CAPTIONS.md").write_text(
        "# Saved structural comparisons\n\n"
        "Stage23. Three approved-v1 cutaways and a fixed Y=32 categorical section. Several major bands "
        "approach the reference geometry. The reference object still has incomplete coverage, and the "
        "prediction contains splits and false positives. The count is from a single target object in the "
        "original-free domain outside the added pseudo-wells. No orientation or fault metric was evaluated.\n\n"
        "Stage25. Full raw 9, including all components, and the pre-registered Y=26 categorical section. "
        "The cap is substantially better localized and has a closer lateral extent. Local feeder differences "
        "remain. The volume ratio and mean bidirectional boundary distance use the full target. "
        "The hits use the original-free domain outside the added pseudo-wells.\n\n"
        "Both cases use a synthetic dual-property proxy, a known Gaussian blur and no added noise. "
        "The same frozen Flow and seed are used within each case. Copy only inserts the hard labels into "
        "the baseline prediction. All sections are unsmoothed raw labels. Three-dimensional renders use "
        "the approved cameras and voxel faces. PNG and PDF are drawn from the same layout.\n", encoding="utf-8")
    print("FIGURES_COMPLETE", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    build(p.parse_args().out.resolve())
