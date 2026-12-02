# Geophysical inversion figures v1

The input manifest records the saved arrays, provenance, coordinates, masks,
units and observation window. The first render freezes common display limits in
the run's `COLOR_LIMITS.json`. Carry that file to another version when figures
must use the same limits. The categorical colors come from `geology_approved_v1`,
which also remains the standard for final 3D renders.

From the repository root, replace `RUN` with the path to a saved run.

```sh
PYTHONPATH=project/geodata-3d-conditional .venv/bin/python -B -m visualization_standards.geophysical_inversion_v1 --manifest RUN/MANIFEST.json --out RUN/redraw
```

`fig01` pairs the reference properties and recorded waveform, following the
separation of observed data and background/true model in [IntraSeismic Fig. 4](https://arxiv.org/html/2312.10568).
`fig02` and `fig03` show the residual and impedance tracks separately, as in
[Richa et al., Fig. 12](https://link.springer.com/article/10.1007/s13202-021-01401-0#Fig12).
`fig03` aligns the reference, background and inversion traces.
`fig04` shows lithology in a separate plate, following [Ravasi and Birnie Figs. 7–8](https://arxiv.org/html/2102.03860).
The renderer reads saved arrays directly and records missing panels in its receipt.

For array-based 3D geology, receiver-line gathers, and physical depth-domain
comparisons in new experiments, see [GeoViz](../../geoviz/README.md).
