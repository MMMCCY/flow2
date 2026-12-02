"""Atomic publication exports with identity, layout and lossless data records."""

import hashlib
import json
from pathlib import Path
import tempfile

from PIL import Image
import numpy as np


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    atomic(path, lambda temp: temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8"))


def atomic(path, operation):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as temp:
        name = Path(temp.name)
    try:
        operation(name)
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def export_figure(figure, output, style, provenance, *, panel_axes=(), panel_dir=None, vector=False):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = {}
    dpi = style["dpi"]
    figure.set_dpi(dpi)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    panel_bounds = [ax.get_tightbbox(renderer).extents for ax in panel_axes]
    figure.set_layout_engine(None)
    for fmt in (("png", "pdf", "svg") if vector else ("png", "pdf")):
        path = output.with_suffix("." + fmt)
        if not path.exists():
            atomic(path, lambda file: figure.savefig(file, dpi=dpi, facecolor="white"))
        paths[path.name] = file_digest(path)
    cropped = []
    with Image.open(output.with_suffix(".png")) as image:
        pixels = list(image.size)
        recorded_dpi = image.info["dpi"]
        if panel_dir is not None:
            margin = round(dpi * .04)
            for i, (x0, y0, x1, y1) in enumerate(panel_bounds):
                panel = panel_dir / f"{output.name}_{chr(97+i)}.png"
                box = (max(0, int(np.floor(x0))-margin), max(0, pixels[1]-int(np.ceil(y1))-margin),
                       min(pixels[0], int(np.ceil(x1))+margin), min(pixels[1], pixels[1]-int(np.floor(y0))+margin))
                if not panel.exists():
                    atomic(panel, lambda file: image.crop(box).save(file, dpi=(dpi, dpi)))
                cropped.append({"file": panel.name, "sha256": file_digest(panel), "pixels": [box[2]-box[0], box[3]-box[1]],
                                "crop_px_in_native_png": box})
    return {"group_files": paths, "panels": cropped, "physical_size_mm": (figure.get_size_inches() * 25.4).tolist(),
            "pixels": pixels, "dpi": list(recorded_dpi), "embedded_3d_rasters": bool(provenance.get("camera")), **provenance}


def export_arrays(directory, name, arrays, *, max_bytes=45 * 1024**2):
    """Pack small arrays and split large shot-axis arrays without a dtype conversion."""
    directory.mkdir(parents=True, exist_ok=True)
    shards, pending, nbytes = [], {}, 0

    def flush():
        nonlocal pending, nbytes
        if not pending:
            return
        path = directory / f"{name}_{len(shards)+1:02d}.npz"
        if not path.exists():
            atomic(path, lambda dest: np.savez_compressed(dest, **pending))
        if path.stat().st_size >= 50 * 1024**2:
            raise ValueError(f"Packed data exceeds 50 MiB: {path}")
        with np.load(path, allow_pickle=False) as archive:
            for key, value in pending.items():
                np.testing.assert_array_equal(archive[key], value, strict=True)
        shards.append({"file": path.name, "bytes": path.stat().st_size, "sha256": file_digest(path),
                       "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in pending.items()}})
        pending, nbytes = {}, 0

    for key, value in arrays.items():
        v = np.asarray(value)
        if v.dtype.hasobject:
            raise ValueError(f"Cannot losslessly export object array {key}")
        if v.nbytes <= max_bytes:
            parts = [(key, v)]
        else:
            rows = max(1, max_bytes // v[0].nbytes)
            parts = [(f"{key}__rows_{i}_{min(i+rows, len(v))}", v[i:i+rows]) for i in range(0, len(v), rows)]
        for part, arr in parts:
            if nbytes + arr.nbytes > max_bytes:
                flush()
            pending[part] = arr
            nbytes += arr.nbytes
    flush()
    return shards
