"""Retrospective Stage28 evaluation after the inference assets have been sealed."""
import argparse
import csv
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
import numpy as np
import torch
from scipy import ndimage

from scripts.paper_figures.style import LABEL_COLORS
from scripts.stage23.evaluate import sealed_prediction
from scripts.stage25.evaluate import surface_distance
from scripts.stage26.common import SPACING, relative_l2
from scripts.stage28_selective_pseudo_wells.run import (
    ARMS, EXPECTED_MODEL, OLD, ROOT, check_condition, file_hash, hard_labels_to_acoustic,
    install_guard, read_json, setup, utc, verify_tensor, write_csv, write_json,
)


def ratio(a, b):
    return a / b if b else None


def target_metrics(pred, truth, domain):
    tp = int((pred & truth & domain).sum())
    fp = int((pred & ~truth & domain).sum())
    positives = int((truth & domain).sum())
    return dict(tp=tp, fp=fp, fn=positives-tp, reference_target=positives,
                coverage=ratio(tp, positives), precision=ratio(tp, tp+fp),
                iou=ratio(tp, fp+positives), volume_ratio=ratio(tp+fp, positives))


def mask_quality(arm, truth, classified, md, keep):
    target = truth == 9
    good = classified == truth
    row = dict(method=arm, candidates=int(md.sum()), retained=int(keep.sum()),
               retention=ratio(int(keep.sum()), int(md.sum())),
               accuracy=ratio(int((keep & good).sum()), int(keep.sum())),
               correct=int((keep & good).sum()), wrong=int((keep & ~good).sum()),
               fixed_target=int((md & target).sum()), target_correct=int((keep & target & good).sum()),
               target_wrong=int((keep & target & ~good).sum()), target_abstained=int((md & target & ~keep).sum()),
               target_label_false_positives=int((keep & ~target & (classified == 9)).sum()),
               background_correct=int((keep & ~target & good).sum()),
               background_wrong=int((keep & ~target & ~good).sum()))
    row["effective_target_recall"] = ratio(row["target_correct"], row["fixed_target"])
    return row


def section_figure(out, truth, predictions, md, ms, rows):
    fig, axes = plt.subplots(1, 5, figsize=(13.8, 3.8), sharey=True, layout="constrained")
    y = 26
    spacing = SPACING / 1000
    lo, hi = -1.92 - spacing / 2, 1.92 + spacing / 2
    extent = (lo, hi, lo, hi)
    cmap = ListedColormap([LABEL_COLORS[i] for i in range(-1, 14)])
    norm = BoundaryNorm(np.arange(-1.5, 14), 15)
    for ax, title, volume in zip(axes, ("Ground truth", "Original wells + surface", "Full pseudo-wells (D)", "Selective pseudo-wells"),
                                 (truth, predictions["A"], predictions["D"], predictions["Selected"])):
        ax.imshow(volume[:, y].T, origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("X (km)")
        ax.set_xticks([-1, 0, 1])
    ax = axes[-1]
    ax.imshow(truth[:, y].T, origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation="nearest", alpha=.16)
    for mask, color, mark, label in ((md & ~ms, "#CB583C", "x", "Abstained"),
                                     (ms, "#1C6E75", ".", "Retained")):
        x, z = np.where(mask[:, y])
        ax.scatter(-1.92 + spacing*x, -1.92 + spacing*z, c=color, marker=mark, s=8, linewidths=.7, label=label)
    ax.set_title("Selective condition mask", fontsize=10, loc="left")
    ax.set_xlabel("X (km)")
    ax.set_xticks([-1, 0, 1])
    ax.legend(frameon=False, loc="upper right", fontsize=8, markerscale=1.5)
    axes[0].set_ylabel("Z (km, upward)")
    for ax in axes:
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.spines[["top", "right"]].set_visible(False)
    hits = {r["arm"]: r["tp"] for r in rows if r["domain"] == "U"}
    fig.suptitle(
        f"Stage28   |   Laccolith at Y=26   •   Target hits outside old pseudo-wells: "
        f"A {hits['A']}, D {hits['D']}, selective {hits['Selected']} of 1,933", x=.014, ha="left", fontsize=13,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"stage28_section_Y26.{suffix}", dpi=260, facecolor="white")
    plt.close(fig)


def evaluate(out):
    install_guard(out, "evaluate")
    torch.set_num_threads(4)
    out_plot = out / "evaluation"
    out_plot.mkdir()
    freeze = read_json(ROOT / "INPUT_FREEZE.json")
    old_eval = read_json(ROOT / "EVALUATION.json")
    old_seal = read_json(ROOT / "CONDITIONS_FROZEN.json")
    seal = read_json(out / "CONDITIONS_FROZEN.json")
    done = read_json(out / "PREDICTIONS_FROZEN.json")
    assert file_hash(out / "CONDITIONS_FROZEN.json") == done["conditions_sha256"]
    assert set(done["new"]) | set(done["aliases"]) == set(ARMS)
    assert done["velocity_evaluations"] == 32 * len(done["new"]) <= 96
    selections = read_json(out / "SELECTION.json")
    flags = {k: verify_tensor(selections["flags"][k]).numpy() for k in ("Md", "Ms", "Mt", "stable_Z")}
    md, ms, mt = (flags[k] for k in ("Md", "Ms", "Mt"))
    orig = check_condition(freeze["original_conditions"])
    m0, v0orig = (orig[k].numpy()[0, 0] for k in ("mask", "values"))
    old = {arm: check_condition(old_seal["conditions"][arm]) for arm in ("D0", "D")}
    conditions = {arm: check_condition(seal["conditions"][arm]) for arm in ARMS}
    conditions.update(A=orig, **old)
    assert np.array_equal(md, old["D"]["mask"].numpy()[0, 0] & ~m0)
    for arm, extra in zip(ARMS, (ms, ms, mt)):
        assert np.array_equal(conditions[arm]["mask"].numpy()[0, 0] & ~m0, extra)
    assets = {}
    pred_t = {}
    for arm, path in (("A", OLD/"arms/A"), ("D0", ROOT/"arms/D0"), ("D", ROOT/"arms/D")):
        receipt, pred_t[arm] = sealed_prediction(path/"predictions/seed42")
        assert receipt["base_hash_after"] == EXPECTED_MODEL and receipt["initial_noise_tensor_sha256"] == freeze["noise"]["tensor_sha256"]
        assert receipt["prediction"] == old_eval["prediction_assets"][arm]
        assets[arm] = receipt["prediction"]
    for arm in ARMS:
        if arm in done["aliases"]:
            assets[arm] = assets[done["aliases"][arm]]
        else:
            receipt = done["new"][arm]
            assert receipt == read_json(out/"predictions"/arm/"receipt.json")
            assert receipt["status"] == "completed" and receipt["nfe"] == 32 and receipt["model_hash"] == EXPECTED_MODEL
            assert receipt["noise_hash"] == freeze["noise"]["tensor_sha256"]
            assets[arm] = receipt["prediction"]
        pred_t[arm] = verify_tensor(assets[arm])
    started = utc()
    er = read_json(OLD / "evaluation_registry.json")
    truth = verify_tensor(er["truth"]).numpy()[0, 0]
    target = truth == 9
    original_free = verify_tensor(er["domains"]["E_original_free"]["mask"]).numpy()[0, 0]
    held = verify_tensor(er["domains"]["E_holdout"]["mask"]).numpy()[0, 0]
    cap = np.zeros_like(target)
    box = er["geometry"]["cap_evaluation_box_indices"]
    cap[tuple(slice(box[k][0], box[k][1] + 1) for k in "xyz")] = True
    common = original_free & ~md
    assert int((target & common).sum()) == 1933 and not (held & md).any()
    preds = {arm: t.numpy()[0, 0] for arm, t in pred_t.items()}
    vd = old["D"]["values"].numpy()[0, 0]
    vp = old["D0"]["values"].numpy()[0, 0]
    zs = md & flags["stable_Z"]
    quality = [mask_quality(arm, truth, vd, md, keep) for arm, keep in
               (("D", md), ("Stable-Z only", zs), ("Selected", ms), ("Matched-thinning", mt))]
    quality += [mask_quality("Prior-same-mask", truth, vp, md, ms)]
    changed = ms & (vp != vd)
    transitions = dict(
        changed=int(changed.sum()), unchanged=int((ms & ~changed).sum()),
        wrong_to_right=int((changed & (vp != truth) & (vd == truth)).sum()),
        right_to_wrong=int((changed & (vp == truth) & (vd != truth)).sum()),
        wrong_to_wrong=int((changed & (vp != truth) & (vd != truth)).sum()),
        spatial_removed_correct=int((zs & ~ms & (vd == truth)).sum()),
        spatial_removed_wrong=int((zs & ~ms & (vd != truth)).sum()),
    )
    with (out/"columns.csv").open(newline="") as stream:
        columns = list(csv.DictReader(stream))
    lengths = [int(n) for c in columns for n in c["segment_lengths"].split(";") if n]
    column_counts = [int(c["retained"]) for c in columns]
    segments = dict(columns=len(columns), columns_with_selected=sum(n > 0 for n in column_counts),
                    points_per_column_quantiles=np.quantile(column_counts, [0, .25, .5, .75, 1]).tolist(),
                    segments=len(lengths), singletons=lengths.count(1),
                    length_quantiles=np.quantile(lengths, [0, .25, .5, .75, 1]).tolist() if lengths else [])
    rows, shape, physics = [], [], []
    table, op = setup()
    obs, sub = (verify_tensor(freeze[k]) for k in ("observation", "subsurface"))
    for arm, p in preds.items():
        m = conditions[arm]["mask"].numpy()[0, 0]
        v = conditions[arm]["values"].numpy()[0, 0]
        original_violations = int(((p != v0orig) & m0).sum())
        extra_violations = int(((p != v) & m & ~m0).sum())
        assert original_violations == extra_violations == 0
        for key, mask in (("U", common), ("holdout", held), ("cap", cap), ("original_free", original_free),
                          ("released_wells", md & ~ms), ("FULL", np.ones_like(target))):
            rows.append(dict(arm=arm, domain=key, evaluation_voxels=int(mask.sum()), **target_metrics(p == 9, target, mask)))
        dist = surface_distance(p == 9, target, [SPACING]*3)
        lab, count = ndimage.label(p == 9, np.ones((3, 3, 3), dtype=bool))
        sizes = np.bincount(lab.ravel())[1:]
        shape.append(dict(arm=arm, assd_m=dist, predicted_voxels=int((p == 9).sum()),
                          truth_voxels=int(target.sum()), target_components=int(count),
                          largest_component=int(sizes.max()) if count else 0,
                          original_condition_violations=original_violations,
                          pseudo_condition_violations=extra_violations,
                          underground_air=int(((pred_t[arm] == -1) & sub).sum())))
        acoustic = hard_labels_to_acoustic(pred_t[arm], table)
        obs_pred = op(acoustic[:, :1], acoustic[:, 1:], sub)
        physics.append(dict(arm=arm, relative_l2=relative_l2(obs_pred, obs), samples=obs.numel(),
                            velocity_policy="hard labels mapped to codebook impedance and slowness"))
    for name, data in (("condition_quality", quality), ("target_metrics", rows), ("shape_metrics", shape),
                       ("physical_errors", physics), ("condition_transitions", [transitions])):
        write_csv(out_plot/f"{name}.csv", data)
    section_figure(out_plot, truth, preds, md, ms, rows)
    result = dict(evaluation_started=started, completed_at=utc(), evaluation_assets=er, prediction_assets=assets,
                  quality=quality, metrics=rows, shape=shape, physics=physics, transitions=transitions,
                  segments=segments, matched_overlap_fraction=selections["matched_overlap_fraction"],
                  new_predictions=done["new_predictions"], velocity_evaluations=done["velocity_evaluations"])
    write_json(out_plot / "EVALUATION.json", result)
    print("EVALUATION_COMPLETE", out_plot, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    evaluate(parser.parse_args().out.resolve())
