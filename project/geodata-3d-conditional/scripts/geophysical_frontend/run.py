"""Run the single depth inversion, seal pseudo-wells, then evaluate and draw."""
import argparse
from datetime import datetime, timezone
import platform
import subprocess
import sys

import scipy
import torch

from scripts.geophysical_frontend.assets import (
    PROJECT, REPO, check_condition, git_inventory, isolate_solver, load_inputs, read_json,
    run_directory, source_inventory, store_tensor, verify_tensor, write_json,
)
from scripts.geophysical_frontend.numerics import (
    BACKGROUND, KAPPA, LATERAL, SOLVER, Z_REF, DepthObjective, hmm_marginals, invert_depth,
    log_centers, nearest_codebook, pseudo_well_values,
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def prepare(out, device):
    isolate_solver()
    torch.set_num_threads(4)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    seal = out / "FRONTEND_SEALED.json"
    if seal.exists():
        raise FileExistsError("Front end already sealed; use --postprocess-only")
    if (out / "SOLVE_STARTED.json").exists() and not (out / "solution.pt").exists():
        raise FileExistsError("A solve was started without a saved solution")
    out.mkdir(parents=True, exist_ok=True)
    input_data = load_inputs(out)
    assets = input_data["assets"]
    rock, mask, values, candidate = (input_data[k] for k in ("rock", "mask", "values", "candidate"))
    centers = log_centers(input_data["tables"])
    for name, value in input_data["configs"].items():
        write_json(out / "configs" / name, value)
    input_path = out / "INPUTS.json"
    inventory = dict(
        case="Stage25 native Laccolith", sources=input_data["sources"], assets=assets,
        observation_identity=input_data["identity"], missing=input_data["missing"],
        rock_physics=input_data["table_meta"], forward=input_data["operator_meta"],
        sample_mask="all", noise=input_data["configs"]["observation_config.json"]["noise"],
        uncertainty_amplitude=input_data["configs"]["observation_config.json"]["uncertainty_amplitude"],
        location=dict(y_index=26, column_x_index=input_data["x"], column_y_index=26),
        git=git_inventory(), source_sha256=source_inventory(),
        python=platform.python_version(), torch=str(torch.__version__),
        scipy=scipy.__version__, device=device, torch_threads=torch.get_num_threads(), dtype="float64",
        optimizer=dict(method="L-BFGS-B", **SOLVER, scale="number of free voxels"),
        objective=dict(z_ref=Z_REF, background=BACKGROUND, lateral=LATERAL, kappa=KAPPA,
                       codebook_log_impedance=centers.tolist()),
        cap_domain="Stage25 inclusive cap box intersected with original-unknown subsurface",
    )
    if input_path.exists():
        previous = read_json(input_path)
        for key in ("assets", "source_sha256", "device", "optimizer", "objective"):
            if inventory[key] != previous[key]:
                raise ValueError(f"Cannot resume with changed {key}")
    else:
        write_json(input_path, inventory)
    bundle = out / "solution.pt"
    if not bundle.exists():
        objective = DepthObjective(input_data["prior"].to(device), input_data["observed"].to(device),
                                   rock.to(device), mask.to(device), centers.to(device),
                                   input_data["operator"])
        write_json(out / "SOLVE_STARTED.json", dict(started_at_utc=utc(), solve_calls=1))
        z, seismic, status = invert_depth(objective, out / "iterations.csv")
        temp = bundle.with_suffix(".partial")
        torch.save(dict(impedance=z, prediction=seismic, status=status), temp)
        temp.replace(bundle)
    saved = torch.load(bundle, map_location="cpu", weights_only=True)
    z, seismic, status = (saved[k] for k in ("impedance", "prediction", "status"))
    prior = input_data["prior"]
    if (not torch.equal(z[~(rock & ~mask)], prior[:, :1][~(rock & ~mask)])
            or not all(torch.isfinite(v).all() for v in (z, seismic))):
        raise ValueError("Saved solution must be finite and retain exact frozen constraints")
    assets["updated_depth"] = store_tensor(out / "arrays/updated_depth.pt", z)
    assets["new_seismic"] = store_tensor(out / "arrays/new_seismic.pt", seismic)
    write_json(out / "SOLVER_RESULT.json", dict(**status, solve_calls=1))

    tables = input_data["tables"]
    new_nearest = nearest_codebook(z, tables, rock, values, mask)
    old_nearest = input_data["old_labels"]
    if input_data["old"] is not None:
        reconstructed = nearest_codebook(input_data["old"][:, :1], tables, rock, values, mask)
        if old_nearest is None:
            old_nearest = reconstructed
            assets["classification_D"] = store_tensor(out / "arrays/classification_D.pt", old_nearest)
        elif not torch.equal(reconstructed, old_nearest):
            raise ValueError("Legacy classification does not match the verified legacy continuous field")
    if old_nearest is not None and (not torch.equal(old_nearest[mask], values[mask])
                                   or (old_nearest[~rock] != -1).any()):
        raise ValueError("Legacy classification violates the common coverage rules")
    hmm, support, accept, hmm_config = hmm_marginals(z, centers, rock, values, mask)
    if (not torch.isfinite(support).all() or (support.masked_select(~rock) != 0).any()
            or not torch.allclose(support.sum(dim=1, keepdim=True), rock.double(), atol=1e-12, rtol=0)):
        raise ValueError("Invalid HMM marginal normalization")
    for key, array in dict(new_nearest=new_nearest, new_hmm=hmm, hmm_support=support, hmm_accept=accept,
                           candidate_accept=candidate & accept, candidate_reject=candidate & ~accept).items():
        assets[key] = store_tensor(out / "arrays" / f"{key}.pt", array)
    write_json(out / "configs/hmm.json", hmm_config)
    conditions = {}
    for variant, added in (("ordinary", candidate), ("selective", candidate & accept)):
        v, m = pseudo_well_values(hmm, values, mask, added)
        directory = out / "conditions" / variant
        record = dict(values=store_tensor(directory / "values.pt", v),
                      mask=store_tensor(directory / "mask.pt", m),
                      original_values=assets["original_values"], original_mask=assets["original_mask"])
        checked = check_condition(record)
        if not torch.equal(checked["mask"] & ~mask, added) or (added & verify_tensor(assets["holdout"])).any():
            raise ValueError("Condition export violated candidate or holdout masks")
        write_json(directory / "CONDITION.json", record)
        conditions[variant] = record
    missing = list(input_data["missing"])
    if old_nearest is None:
        missing.append("classification_D")
    write_json(seal, dict(sealed_at_utc=utc(), assets=assets, missing=missing, conditions=conditions,
                          candidate_count=int(candidate.sum()), retained_count=int((candidate & accept).sum()),
                          holdout_added=0, truth_access=False))


def postprocess(out, run_id):
    if not (out / "FRONTEND_SEALED.json").is_file():
        raise FileNotFoundError("Front end must be sealed before evaluation")
    subprocess.run([sys.executable, "-B", "-m", "scripts.geophysical_frontend.evaluate",
                    "--run-id", run_id], cwd=REPO, check=True)
    subprocess.run([sys.executable, "-B", "-m", "visualization_standards.geophysical_inversion_v1",
                    "--manifest", str(out / "MANIFEST.json"), "--out", str(out / "figures")],
                   cwd=REPO, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--solve-only", action="store_true", help="Stop after sealing conditions")
    mode.add_argument("--postprocess-only", action="store_true", help="Use an already sealed front end")
    args = parser.parse_args()
    out = run_directory(args.run_id)
    if not args.postprocess_only:
        prepare(out, args.device)
    if not args.solve_only:
        postprocess(out, args.run_id)


if __name__ == "__main__":
    main()
