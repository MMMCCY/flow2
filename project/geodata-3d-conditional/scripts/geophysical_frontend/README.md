# Depth-domain geophysical front end v1

The Stage25 synthetic observation and Stage26 acoustic codebook, prior, historical
solution and well layout are frozen inputs. The solver changes log impedance
only in original-unknown subsurface cells, runs the existing differentiable
convolutional operator with fixed A slowness, and minimizes the declared objective
with box-constrained L-BFGS-B. The full time record enters the objective.

Nearest-codebook and HMM mappings both use the same new continuous solution.
The HMM follows the idea of vertical class transitions after seismic inversion
described by [Feng et al.](https://doi.org/10.1016/j.marpetgeo.2018.03.004).
Its emission scale is synthetic and fixed by the codebook. Selective pseudo-wells
use the sealed posterior-support, center-distance and run-length rules.

Run from the repository root.

```sh
PYTHONPATH=project/geodata-3d-conditional OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -B -m scripts.geophysical_frontend.run --run-id run_20261130_v1 --device cpu
```

The run saves a recoverable numerical bundle before mapping. If evaluation or
rendering fails after the seal, repeat the command with `--postprocess-only`.
The independent evaluator is `scripts.geophysical_frontend.evaluate`. It uses
truth after sealing, reports fixed holdout and the Stage25 cap-box intersected
with original-unknown subsurface, and builds the figure manifest. Holdout
excludes added hard conditions. Its seismic traces participate in inversion.

Use [geophysical_inversion_v1](../../visualization_standards/geophysical_inversion_v1/)
for independent redraws and subsequent front-end experiments.
