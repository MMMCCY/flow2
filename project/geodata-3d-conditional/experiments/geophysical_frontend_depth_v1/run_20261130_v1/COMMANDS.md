# LabRS commands

Connected as `xmj` using the configured `labrs-codex` SSH host. Commands below
ran in `/home/xmj/mcy/flowtrain_stochastic_interpolation-main`.

```sh
project_path=project/geodata-3d-conditional
out="$project_path/experiments/geophysical_frontend_depth_v1/run_20261130_v1"
export PYTHONPATH="$PWD/$project_path"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1

.venv/bin/python -B -m pytest -q -p no:cacheprovider \
  "$project_path/scripts/geophysical_frontend/test_frontend.py" \
  "$project_path/tests/test_phase4_seismic.py" \
  "$project_path/tests/test_phase5a_seismic_inversion.py" \
  "$project_path/scripts/stage26/test_stage26.py::test_log_impedance_classifier_uses_all_classes_first_tie_air_and_original_priority"

.venv/bin/python -B -m scripts.geophysical_frontend.run --run-id run_20261130_v1 --device cpu

.venv/bin/python -B -m scripts.geophysical_frontend.run --run-id run_20261130_v1 --postprocess-only
.venv/bin/python -B -m visualization_standards.geophysical_inversion_v1 \
  --manifest "$out/MANIFEST.json" --out "$out/redraw"
```

The 26 focused tests passed. The first main invocation sealed the solution and
pseudo-wells before a Matplotlib 3.8 title-argument error. The first postprocess
resumption repaired that error and produced the four plates. The final
postprocess resumption improved section tick spacing and recorded panel names
and source hashes. The independent redraw used the final manifest and pinned
color limits. See `VERIFICATION.json` for the saved-array and figure checks.
