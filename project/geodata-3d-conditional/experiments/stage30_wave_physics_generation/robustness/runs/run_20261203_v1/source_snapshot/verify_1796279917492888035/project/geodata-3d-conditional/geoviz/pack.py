"""Lossless Stage30 plot inputs and VTK round-trip exports."""

from pathlib import Path

import numpy as np

from .comparison import paired_changes, target_errors, target_geometry
from .contracts import VolumeData
from .coordinates import vtk_grid
from .export import atomic, export_arrays, file_digest, write_json


def pack(data, output, seeds):
    import pyvista as pv

    g, c = data.geometry, data.condition
    target = int(data.truth["target_raw_id"])
    volumes = data.velocities(stages=True)
    arrays = {"truth_raw": data.truth["raw"], "U": c.unknown, "S": c.support, "M0": c.known, "known_labels": c.values,
              "xyz_to_m": data.public["xyz_to_m"], "well_xy_indices": c.well_xy, "surface_z_m": c.surface_z_m,
              "target_raw_id": data.truth["target_raw_id"], "vp_codebook_m_s": data.public["vp_codebook"],
              **{axis.lower() + "_m": values for axis, values in zip("XYZ", g.axes)}}
    arrays.update({name.lower().replace(" ", "_") + "_vp_m_s": volume.values for name,volume in volumes.items()})
    vtk_records = {}

    def vtr(key, value):
        grid = vtk_grid(value, g, key)
        file = output / "vtk" / f"{key}.vtr"
        if not file.exists():
            atomic(file, grid.save)
        readback = pv.read(file)
        from_points = value.kind == "continuous" and g.support == "nodes"
        values = readback.point_data[key] if from_points else readback.cell_data[key]
        np.testing.assert_array_equal(values.reshape(g.shape, order="F"), value.values)
        np.testing.assert_allclose(readback.bounds, g.bounds, rtol=0, atol=1e-9)
        for axis, reference in zip((readback.x, readback.y, readback.z), g.axes if from_points else g.edges):
            np.testing.assert_array_equal(axis, reference)
        vtk_records[str(file.relative_to(output))] = {"sha256": file_digest(file), "attachment": "point" if from_points else "cell",
                                                     "point_count": readback.n_points, "cell_count": readback.n_cells}

    for name, vol in volumes.items():
        vtr(name.lower().replace(" ", "_") + "_vp_m_s", vol)
    vtr("true_labels", VolumeData(data.truth["raw"], "categorical"))
    methods = {"True": "true", "Flow-only": "flow_only", "Guided": "guided"}
    all_labels = {"true": data.truth["raw"]}
    for seed in seeds:
        raw, effective = (data.volumes(seed, rep) for rep in ("raw", "effective"))
        for name in ("Flow-only", "Guided"):
            prefix=f"seed{seed}_{methods[name]}"
            arrays.update({prefix+"_raw": raw[name].values, prefix+"_effective": effective[name].values})
            arrays[prefix+"_interface"] = data.interfaces(seed)[methods[name]+"_interface_mask"] if name == "Flow-only" else data.interfaces(seed)["physics_guided_interface_mask"]
            vtr(prefix+"_effective", effective[name])
            all_labels[prefix] = effective[name].values
            arrays[prefix+"_target_error"] = target_errors(data.truth["raw"], effective[name].values, c.unknown, target)
        arrays[f"seed{seed}_paired_changes"] = paired_changes(data.truth["raw"], effective["Flow-only"].values, effective["Guided"].values, c.unknown)
    arrays["truth_interface"] = data.interfaces(seeds[0])["truth_interface_mask"]
    for name, labels in all_labels.items():
        metrics = target_geometry(labels, g, target, support=c.support)
        arrays.update({f"{name}_target_{key}": value for key,value in metrics.items()})
        from .geology import visible_surface
        mesh = visible_surface(VolumeData(labels,"categorical"),g,metrics["body"])
        file = output / "vtk" / f"{name}_target.vtp"
        if not file.exists():
            atomic(file, mesh.save)
        readback = pv.read(file)
        np.testing.assert_array_equal(readback.points, mesh.points)
        np.testing.assert_array_equal(readback.faces, mesh.faces)
        np.testing.assert_array_equal(readback.cell_data["value"], target)
        vtk_records[str(file.relative_to(output))] = {"sha256":file_digest(file),"cell_count":readback.n_cells,
                                                     "category":target,"bounds_m":list(readback.bounds)}

    data_dir = output / "data"
    exports = export_arrays(data_dir, "stage30_plot_assets", arrays)
    survey = data.survey
    exports.extend(export_arrays(data_dir,"survey",{**data.survey_arrays,"source_xyz_m":survey.source_xyz_m,
        "receiver_xyz_m":survey.receiver_xyz_m,"shot_ids":survey.shot_ids,"receiver_ids":survey.receiver_ids,"time_s":data.time_s,
        "train_ids":survey.train_ids,"heldout_ids":survey.heldout_ids}))
    exports.extend(export_arrays(data_dir,"observations",data.load("private/observations.npz")))
    for seed in seeds:
        exports.extend(export_arrays(data_dir,f"seed{seed}_prediction",data.predictions(seed)))
        write_json(data_dir/f"seed{seed}_sealed_metrics.json",data.evaluation(seed))
        write_json(data_dir/f"seed{seed}_guidance_history.json", {key:data.generation(seed)[key] for key in ("trace","candidates","chosen")})
        for name in ("class_metrics.csv","signal_noise_metrics.csv"):
            content=data.load(data.base(seed)+"evaluation/"+name)
            atomic(data_dir/f"seed{seed}_{name}",lambda path:path.write_text(content,encoding="utf-8"))
    identity, fine = data.fine_grid()
    exports.extend(export_arrays(data_dir,"fine_grid",fine))
    write_json(data_dir/"fine_grid_metrics.json", identity)
    write_json(data_dir/"fwi_history.json",data.inversion())
    write_json(data_dir/"fwi_fixed_band.json",data.fwi_diagnostics())
    atomic(data_dir/"DATA_DICTIONARY.md",lambda path:path.write_text("""# Stage30-V data dictionary

All values are lossless archive copies or deterministic display fields. Array axes are XYZ for volumes, XY for column maps and shot/receiver/time for gathers. Coordinates are meters, time seconds, Vp m/s and scalar wave amplitudes code units. Chunk keys `__rows_i_j` use half-open intervals on axis zero. The manifests enumerate dtype and shape.

- `raw` and `effective` reproduce the archived decode variants. `S` is geologic support, `M0` is original observed support and `U = S & ~M0`. The `interface` fields reproduce archived U endpoints.
- `target_present`, `target_segments`, `target_single_interval` identify valid columns and interval counts. Outer contacts use the support edges of the extreme target samples. Thickness sums physical voxel widths across every segment. Outer-contact differences are plotted only for common single-interval columns. NaN marks absent values.
- `paired_changes` codes 0, 1, 2, 3 represent both correct, corrected, newly wrong, and still wrong. `target_error` codes 0, 1, 2, 3 represent other U, true positive, false positive, and false negative. −1 marks outside U.
- Selected FWI identity remains in the original seal and input inventory. Stage-end velocity copies are also retained. Source wavelet is on the solver time grid. `time_s` is the recorded gather grid.
- VTK rectilinear grids use physical meter axes and Fortran ordering. Velocities are nodal and labels are exact Voronoi-support cells clipped at the original node bounds. Target meshes contain every visible exterior voxel face.
""",encoding="utf-8"))
    return {"data_shards":exports,"vtk":vtk_records,"target_geometry":
            {key:{"eligible_columns":int(arrays[f"{key}_target_present"].sum()),
                  "multi_interval_columns":int((arrays[f"{key}_target_segments"]>1).sum())} for key in all_labels}}
