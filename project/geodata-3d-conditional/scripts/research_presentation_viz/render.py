"""Headless figure and independently reusable panel exports."""


import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import torch

from geoviz.comparison import target_geometry
from geoviz.contracts import ConditionData, DisplaySpec, GatherData, Geometry, VolumeData
from geoviz.coordinates import sample_edges
from geoviz.export import atomic, export_figure, file_digest, write_json
from geoviz.geology import _viewer, camera_pose, plot_section, render_geology, visible_surface
from geoviz.seismic import plot_shot_gather, plot_survey, plot_trace_comparison, trace_indices
from geoviz.styles import apply_limits, label_cmap, plot_context
from scripts.stage30.wave import DataBands, depth_to_xyz, extended_velocity
from scripts.stage30_r.render import setup_style

from .assets import ROBUST, SEEDS

MODELS = {"Truth": "Reference geology", "A": "Borehole-conditioned Flow",
          "B30": "Physics-guided Flow", "R1": "Refined physics-guided Flow"}
TRACE_STYLE = {"Observed": ["#28323b", "-"], "A": ["#44779d", "--"],
               "B30": ["#b16442", "-."], "R1": ["#168476", "-"]}


def plate(n, rows=1, width=3., height=2.85):
    fig, ax = plt.subplots(rows, n, figsize=(max(4., width * n), height * rows),
                           layout="constrained", squeeze=False)
    return fig, ax


class Figures:
    def __init__(self, data, out, device="cuda:0", render_only=False):
        self.data, self.out, self.device, self.render_only = data, out, device, render_only
        self.style, self.preset = setup_style()
        self.style.update(dpi=300, font_pt=10, label_pt=12, amplitude_cmap="RdBu_r")
        self.style["methods"].update(TRACE_STYLE)
        self.view = {**self.preset["view"], "viewport_px": [1200, 1000]}
        self.records = {}
        self.scene_cache = {}
        self.context = {}

    @property
    def geometry(self):
        self.data.record(self.data.root / "public/conditions.npz", "Stage30")
        return self.data.adapter.geometry

    @property
    def cuts(self):
        self.data.config
        return self.data.adapter.section_indices

    def publish(self, name, fig, ax=(), *, group="standard", vector=False, **metadata):
        ax = list(ax)
        output = self.out / "figures" / group / name
        inputs = [self.data.inventory.rows[p] for p in sorted(self.data.used)]
        meta = {"figure": name, "group": group, "task": self.task, "font": self.style["font"],
                "palette": self.style["palette_reference"], "inputs": inputs, **self.context, **metadata}
        # Record the layout before evaluating the tight extents below.
        fig.set_dpi(self.style["dpi"])
        fig.canvas.draw()
        fig.set_layout_engine(None)
        for fmt in ("png", "pdf", "svg") if vector else ("png", "pdf"):
            atomic(output.with_suffix("." + fmt), lambda p: fig.savefig(p, dpi=self.style["dpi"],
                   facecolor="white", bbox_inches="tight", pad_inches=.13))
        record = export_figure(fig, output, self.style, meta, vector=vector)
        record["physical_size_mm"] = [px * 25.4 / dpi for px, dpi in zip(record["pixels"], record["dpi"])]
        record["panel_titles"] = [a.get_title() for a in ax]
        # Suppress neighbouring axes, shared figure legends and whole-figure
        # titles before saving a panel. Shared color limits stay on the artists.
        for artist in [*fig.legends, *fig.texts]:
            artist.set_visible(False)
        for axis in fig.axes:
            axis.set_visible(False)
        for i, axis in enumerate(ax, 1):
            axis.set_visible(True)
            title = axis.get_title()
            suffixes = (f"_{chr(96+i)}", f"__{i:02d}")
            for suffix, label in zip(suffixes, (title, "")):
                axis.set_title(label)
                bounds = axis.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
                panel = self.out / "panels" / f"{name}{suffix}.png"
                atomic(panel, lambda p: fig.savefig(p, dpi=self.style["dpi"], bbox_inches=bounds.padded(.11),
                                                   facecolor="white"))
                record["panels"].append({"file": panel.name, "sha256": file_digest(panel),
                                         "description": "single axes, title-free" if not label else "single axes"})
            axis.set_visible(False)
        self.records[name] = record
        plt.close(fig)

    def pure(self, name, img):
        path = self.out / "panels" / f"{name}.png"
        raster = Image.fromarray(img)
        border = 22
        fill = (255, 255, 255, 0) if raster.mode == "RGBA" else "white"
        frame = Image.new(raster.mode, (raster.width + 2*border, raster.height + 2*border), fill)
        frame.paste(raster, (border, border))
        atomic(path, lambda p: frame.save(p, dpi=(300, 300)))
        return {"file": path.name, "sha256": file_digest(path), "pixels": list(frame.size)}

    def categorical(self, name, values, *, geometry=None, cut=False, target=None, pure_names=None, **meta):
        geometry = self.geometry if geometry is None else geometry
        fig, grid = plate(len(values), width=2.65, height=2.95)
        cameras = []
        for i, (ax, (label, arr)) in enumerate(zip(grid[0], values.items())):
            volume = VolumeData(arr, "categorical")
            key = (id(arr), cut, target)
            if key not in self.scene_cache:
                self.scene_cache[key] = (arr, *render_geology(volume, geometry, self.style, self.view,
                                                             cut=cut, target=target, outline=target is not None))
            _, img, pose = self.scene_cache[key]
            ax.imshow(img, interpolation="none")
            ax.set_axis_off()
            ax.set_title(label)
            scene = {"model": label, **pose}
            if pure_names:
                scene["panel"] = self.pure(pure_names[i], img)
            cameras.append(scene)
        if target is None:
            present = sorted(set(np.concatenate([np.unique(a) for a in values.values()]).tolist()) - {-1})
            fig.legend(handles=[Patch(color=self.style["category_colors"][str(k)], label=f"Raw {k}") for k in present],
                       ncol=min(2 * len(values), 9, len(present)), loc="outside lower center", fontsize=8)
        else:
            fig.legend(handles=[Patch(color=self.style["category_colors"][str(target)], label=f"Target layer · raw {target}")],
                       loc="outside lower center", fontsize=9)
        self.publish(name, fig, grid.ravel(), camera=cameras, models=list(values), units="raw ID",
                     representation=meta.pop("representation", "effective"), target_raw_id=target, **meta)

    def sections(self, name, values, *, axes=("Y",), geometry=None, continuous=False, limits=None,
                 cmap=None, unit=None, **meta):
        geometry = self.geometry if geometry is None else geometry
        rows, n = len(axes), len(values)
        fig, grid = plate(n, rows, height=2.75)
        options = {}
        if continuous:
            options = dict(cmap=cmap or self.style["continuous_cmap"], vmin=limits[0], vmax=limits[1])
        for row, axis in enumerate(axes):
            for column, (label, arr) in enumerate(values.items()):
                ax = grid[row, column]
                image = plot_section(VolumeData(arr, "continuous" if continuous else "categorical"),
                                     geometry, axis, self.cuts[axis], self.style, ax=ax, **options)
                ax.set_title(f"{label}" if rows == 1 else f"{label}\n{self.cut_label(axis, geometry)}")
        if continuous:
            fig.colorbar(image, ax=list(grid.ravel()), shrink=.76, label=unit or "Vp (m/s)")
        else:
            present = sorted(set(np.concatenate([np.unique(a) for a in values.values()]).tolist()))
            fig.legend(handles=[Patch(color=self.style["category_colors"][str(k)],
                                      label="Air" if k == -1 else f"Raw {k}") for k in present],
                       ncol=min(max(4, 2 * len(values) + 1), 10, len(present)), loc="outside lower center", fontsize=8)
        self.publish(name, fig, grid.ravel(), models=list(values), units=unit or ("m/s" if continuous else "raw ID"),
                     color_limits=limits, color_map=cmap or (self.style["continuous_cmap"] if continuous else "raw ID"),
                     sections={axis: {"index": self.cuts[axis], "coordinate_m": float(geometry.axes["XYZ".index(axis)][self.cuts[axis]])}
                               for axis in axes}, **meta)

    def cut_label(self, axis, geometry):
        return f"{axis} = {geometry.axes['XYZ'.index(axis)][self.cuts[axis]] / 1000:+.2f} km"

    def scene(self, geometry, add, *, transparent=False):
        pose = camera_pose(geometry, self.view)
        pv, plotter = _viewer(self.view)
        try:
            add(pv, plotter)
            plotter.camera_position = [pose["position_m"], pose["focal_point_m"], pose["view_up"]]
            plotter.camera.parallel_projection = True
            plotter.camera.parallel_scale = pose["parallel_scale_m"]
            plotter.show(interactive=False, auto_close=False)
            assert plotter.camera.parallel_projection
            np.testing.assert_allclose(plotter.camera.position, pose["position_m"], atol=1e-7, rtol=0)
            raster = plotter.screenshot(return_img=True, transparent_background=transparent)
            pose["render_window"] = plotter.render_window.GetClassName()
            return raster, pose
        finally:
            plotter.close()

    def scene_plate(self, name, scenes, *, group="standard", **metadata):
        fig, grid = plate(len(scenes), width=3.25, height=3.45)
        for ax, (label, image, _) in zip(grid[0], scenes):
            ax.imshow(image, interpolation="none")
            ax.set_axis_off()
            ax.set_title(label)
        self.publish(name, fig, grid.ravel(), group=group, camera=[p for _, _, p in scenes], **metadata)

    def conditions(self):
        p, g = self.data.public, self.geometry
        condition = ConditionData(p["S"], p["M0"], p["values"], p["surface_z"], p["boreholes"])
        x, y, z = g.axes
        well = np.zeros(g.shape[:2], bool)
        well[tuple(condition.well_xy.T)] = True
        np.testing.assert_array_equal(condition.known, well[..., None] | p["surface_mask"])
        assert np.all(condition.known[well])
        surface_rock = p["surface_mask"] & condition.support & ~well[..., None]
        np.testing.assert_array_equal(condition.known & ~condition.support, ~condition.support)
        self.data.verification["F02_conditions"] = {"well_count": len(condition.well_xy),
            "air_condition_voxels": int((condition.known & ~condition.support).sum()),
            "surface_rock_conditions_off_well": int(surface_rock.sum()),
            "unknown_underground_voxels": int(condition.unknown.sum())}
        self.context = {"condition_source": "Stage30 public only", "well_indices_xy": condition.well_xy.tolist()}
        colors = self.style["category_colors"]
        xx, yy = np.meshgrid(x, y, indexing="ij")

        def make(pv, plotter):
            plotter.add_mesh(pv.Box(bounds=g.bounds).outline(), color="#647583", opacity=.8, line_width=2)
            plotter.add_mesh(pv.StructuredGrid(xx, yy, condition.surface_z_m), color="#a7b9c6", opacity=.29)
            if surface_rock.any():
                mesh = visible_surface(VolumeData(condition.values, "categorical"), g, surface_rock)
                cmap, _ = label_cmap(self.style)
                plotter.add_mesh(mesh, scalars="value", cmap=cmap, clim=[-1.5, 13.5],
                                 opacity=.46, show_scalar_bar=False)
            for i, j in condition.well_xy:
                for k in np.flatnonzero(condition.known[i, j] & condition.support[i, j]):
                    bottom, top = g.edges[2][k:k+2]
                    top = min(top, condition.surface_z_m[i, j])
                    if top > bottom:
                        a, b = (x[i], y[j], bottom), (x[i], y[j], top)
                        plotter.add_mesh(pv.Line(a, b).tube(radius=28), color=colors[str(int(condition.values[i, j, k]))])

        img, pose = self.scene(g, make, transparent=True)
        panel = self.pure("F02_conditions_3d_transparent", img)
        self.scene_plate("F02_conditions_3d", [("Public surface and eight boreholes", img, pose)],
                         units="m, raw ID", pure_panels=[panel], unknown_region="transparent bounding frame",
                         surface_conditions="public air and shallow solid surface cells; wells drawn separately")
        fig, ax = plt.subplots(figsize=(5, 4.4), layout="constrained")
        surface = condition.surface_z_m
        if np.ptp(surface) <= 1e-9:
            ax.set_facecolor("#e9f0f4")
            ax.set_title(f"Public surface · elevation {surface.mean()/1000:+.3f} km")
        else:
            image = ax.contourf(x/1000, y/1000, surface.T/1000, cmap="Blues", levels=10)
            fig.colorbar(image, ax=ax, label="Surface elevation (km)")
        for n, (i, j) in enumerate(condition.well_xy, 1):
            ax.scatter(x[i]/1000, y[j]/1000, c="#ad5737", s=24)
            offset = (-20,-8) if n == 6 else (-20,5) if n == 7 else (4,4)
            ax.annotate(f"W{n}", (x[i]/1000, y[j]/1000), xytext=offset, textcoords="offset points")
        ax.set(xlabel="X (km)", ylabel="Y (km)", aspect="equal",
               xlim=np.array(g.bounds[:2])/1000+[-.16,.16], ylim=np.array(g.bounds[2:4])/1000+[-.16,.16])
        self.publish("F02_well_layout", fig, [ax], vector=True, units="km",
                     surface_elevation_range_m=[float(surface.min()),float(surface.max())])
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        observed = np.array([np.where(condition.support[i, j] & condition.known[i, j],
                                      condition.values[i, j], np.nan) for i, j in condition.well_xy])
        cm, norm = label_cmap(self.style)
        ax.pcolormesh(np.arange(len(observed)+1), g.edges[2]/1000, observed.T, cmap=cm, norm=norm,
                      shading="flat")
        ax.set(xticks=np.arange(len(observed))+.5, xticklabels=[f"W{i+1}" for i in range(len(observed))],
               ylabel="Elevation (km)")
        ax.vlines(np.arange(1,len(observed)),g.edges[2][0]/1000,g.edges[2][-1]/1000,
                  color="white",linewidth=1.2)
        ids = np.unique(observed[np.isfinite(observed)]).astype(int)
        fig.legend(handles=[Patch(color=colors[str(i)], label=f"Raw {i}") for i in ids],
                   loc="outside lower center", ncol=8)
        self.publish("F02_well_logs", fig, [ax], vector=True, units="km, raw ID")

    def vp_limits(self):
        p = self.data.config["petrophysics"]
        return [float(min([p["cover_vp_m_s"], *p["raw_class_vp_m_s"]])),
                float(max([p["cover_vp_m_s"], *p["raw_class_vp_m_s"]]))]

    def velocity_scene(self, values, geometry, selected):
        lo, hi = self.vp_limits()
        volume = VolumeData(values, "continuous", "m/s")

        def draw(pv, plotter):
            surface = visible_surface(volume, geometry, selected)
            plotter.add_mesh(surface, scalars="value", cmap=self.style["continuous_cmap"], clim=[lo, hi],
                             smooth_shading=False, show_scalar_bar=False, ambient=self.view["ambient"])
        return self.scene(geometry, draw)

    def physical_geometry(self):
        s = self.data.json(self.data.root / "public/survey.json")
        g = self.geometry
        h = np.asarray(s["spacing_xyz"])
        side, top, bottom = [s[k] for k in ("edge_padding", "top_cover", "bottom_padding")]
        upper = Geometry.uniform((g.shape[0]+2*side, g.shape[1]+2*side, g.shape[2]+top+bottom),
                                 [g.axes[0][0]-side*h[0], g.axes[1][0]-side*h[1], g.axes[2][0]-bottom*h[2]], h)
        pml = s["pml_width_cells"]
        bounds = (np.asarray(upper.bounds).reshape(3, 2) + np.column_stack((-pml*h, pml*h))).ravel()
        return upper, bounds, s

    def property_mapping(self):
        g, truth = self.geometry, self.data.truth
        named = {"Truth": {"effective": truth["raw"], "vp": truth["vp"]},
                 **{name: self.data.model(42, name) for name in ("A", "B30", "R1")}}
        ext, _, s = self.physical_geometry()
        cover = self.data.config["petrophysics"]["cover_vp_m_s"]
        photos = []
        for name, row in named.items():
            lith, camera = render_geology(VolumeData(row["effective"], "categorical"), g, self.style, self.view)
            vp, vp_camera = self.velocity_scene(row["vp"], g, self.data.support)
            self.pure(f"F05_{name}_lithology", lith)
            self.pure(f"F05_{name}_Vp", vp)
            if name == "Truth":
                photos = [("Reference lithology", lith, camera), ("Mapped Vp · underground", vp, vp_camera)]
        fig, grid = plate(2, width=3.5, height=3.6)
        for ax, (name, image, _) in zip(grid[0], photos):
            ax.imshow(image)
            ax.set_axis_off()
            ax.set_title(name)
        sm = plt.cm.ScalarMappable(norm=Normalize(*self.vp_limits()), cmap=self.style["continuous_cmap"])
        fig.colorbar(sm, ax=grid[0,1], label="Vp (m/s)", shrink=.75)
        pure_panels = [{"file": f"F05_{i}_{suffix}.png",
                        "sha256": file_digest(self.out / "panels" / f"F05_{i}_{suffix}.png")}
                       for i in named for suffix in ("lithology","Vp")]
        self.publish("F05_lithology_to_vp_3d", fig, grid.ravel(), seed=42, units="raw ID, m/s",
                     color_limits=self.vp_limits(), camera=[pose for _,_,pose in photos], pure_panels=pure_panels)
        fig, ax = plate(2)
        cm = self.style["continuous_cmap"]
        spec = (("Lithology", truth["raw"], "categorical", {}),
                ("Vp", truth["vp"], "continuous", dict(cmap=cm, vmin=self.vp_limits()[0], vmax=self.vp_limits()[1])))
        for a, (name, array, kind, opts) in zip(ax[0], spec):
            im = plot_section(VolumeData(array, kind), g, "Y", self.cuts["Y"], self.style, ax=a, **opts)
            a.set_title(name)
        fig.colorbar(im, ax=ax[0, 1], label="Vp (m/s)")
        self.publish("F05_lithology_to_vp_sections", fig, ax.ravel(), color_limits=self.vp_limits(),
                     units="raw ID, m/s", cut=self.cut_label("Y", g))
        ids = np.unique(truth["raw"][self.data.support]).astype(int)
        fig, a = plt.subplots(figsize=(6, 3.6), layout="constrained")
        vp = self.data.public["vp_codebook"][ids]
        a.bar([str(i) for i in ids], vp, color=[self.style["category_colors"][str(i)] for i in ids])
        a.bar_label(a.containers[0], fmt="%.0f", fontsize=8)
        a.set(xlabel="Raw lithology ID", ylabel="Vp (m/s)", ylim=(0, float(vp.max()) * 1.16))
        self.publish("F05_codebook", fig, [a], vector=True, codebook={int(i): float(v) for i, v in zip(ids, vp)},
                     cover_vp_m_s=cover, units="m/s")
        orig = torch.from_numpy(truth["vp"])
        volume = depth_to_xyz(extended_velocity(orig, s["top_cover"], s["edge_padding"], s["bottom_padding"], cover))
        side, bottom = s["edge_padding"], s["bottom_padding"]
        nx, ny, nz = g.shape
        np.testing.assert_array_equal(volume.numpy()[side:side+nx, side:side+ny, bottom:bottom+nz], truth["vp"])
        self.data.verification["F05_xyz_and_extended_velocity"] = True
        fig, grid = plate(2, width=3.6)
        for ax, array, xy, k, title in ((grid[0, 0], truth["vp"], g, self.cuts["Y"], "Geologic grid"),
                                          (grid[0, 1], volume.numpy(), ext, self.cuts["Y"] + side, "Solver domain · interior")):
            im = plot_section(VolumeData(array, "continuous"), xy, "Y", k, self.style, ax=ax, cmap=cm,
                              vmin=self.vp_limits()[0], vmax=self.vp_limits()[1])
            ax.set_title(title)
        grid[0, 1].add_patch(plt.Rectangle((g.bounds[0]/1000, g.bounds[4]/1000),
                            (g.bounds[1]-g.bounds[0])/1000, (g.bounds[5]-g.bounds[4])/1000,
                            fill=False, ec="white", ls="--", lw=1.2))
        fig.colorbar(im, ax=list(grid[0]), label="Vp (m/s)")
        self.publish("F05_extended_physical_domain", fig, grid.ravel(), color_limits=self.vp_limits(),
                     units="m/s", cut=self.cut_label("Y", g), domain="extended velocity interior, excludes PML")

    def survey(self):
        for path in ("public/survey.npz", "public/survey.json", "observations/train.npz",
                     "observations/heldout/heldout.npz", "private/geometry/HOLDOUT.json"):
            self.data.record(self.data.root / path, "Stage30")
        return self.data.adapter.survey

    def acquisition(self):
        g, survey = self.geometry, self.survey()
        ext, absorbing, s = self.physical_geometry()
        truth = self.data.truth["raw"]
        train = list(survey.train_ids)
        held = list(survey.heldout_ids)
        self.context = {"units": "m", "source_ids_train": train, "source_ids_heldout": held,
                        "receivers_per_shot": len(survey.receiver_ids), "plane_elevation_m": s["plane_z_m"],
                        "solver_index_axes": "depth, Y, X", "physical_axes": "X, Y, Z-up"}
        self.data.verification["F06_survey_coordinates"] = {**self.context, "checked_by": "Stage30.survey"}
        source_xyz, rec_xyz = survey.source_xyz_m, survey.receiver_xyz_m

        def geology(pv, plotter):
            mesh = visible_surface(VolumeData(truth, "categorical"), g, self.data.support)
            cmap, _ = label_cmap(self.style)
            plotter.add_mesh(mesh, scalars="value", cmap=cmap, clim=[-1.5, 13.5], show_scalar_bar=False,
                             ambient=.65, opacity=.88)

        for name, shot in [("F06_acquisition_3d", None), ("F06_single_shot_geometry", 0)]:
            def draw(pv, plotter):
                geology(pv, plotter)
                valid = np.ones(len(rec_xyz), bool) if shot is None else survey.valid[shot]
                plotter.add_points(rec_xyz[valid], color="#2f5881", point_size=8, render_points_as_spheres=True)
                if shot is None:
                    plotter.add_points(source_xyz[train], color="#1a756a", point_size=20, render_points_as_spheres=True)
                    plotter.add_points(source_xyz[held], color="#ad5737", point_size=20, render_points_as_spheres=True)
                else:
                    plotter.add_points(source_xyz[[shot]], color="#ad5737", point_size=18, render_points_as_spheres=True)
                    idx = survey.line(shot, "X")
                    idx = idx[valid[idx]]
                    for r in idx[[0, -1]]:
                        plotter.add_mesh(pv.Line(source_xyz[shot], rec_xyz[r]), color="#334954", line_width=2)
            img, pose = self.scene(g, draw)
            fig, grid = plate(1, width=5, height=4)
            ax = grid[0, 0]
            ax.imshow(img)
            ax.set_axis_off()
            ax.set_title("3D acquisition" if shot is None else "Shot 0 · valid receiver spread")
            items = [("Receivers", "#2f5881"), ("Training sources", "#1a756a"), ("Held-out sources", "#ad5737")] if shot is None else [
                ("Valid receivers", "#2f5881"), ("Shot 0", "#ad5737")]
            fig.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in items],
                       ncol=len(items), loc="outside lower center")
            self.publish(name, fig, [ax], camera=pose, shot=shot)
        fig, ax = plt.subplots(figsize=(6.2, 4.4), layout="constrained")
        plot_survey(survey, g, self.style, ax=ax, condition=self.data.adapter.condition)
        self.publish("F06_acquisition_top", fig, [ax], vector=True)
        fig, ax = plt.subplots(figsize=(5.9, 5), layout="constrained")
        for bounds, color, label in [(absorbing, "#8398b0", "PML outer bound"), (ext.bounds, "#c27b43", "Extended solver grid"),
                                     (g.bounds, "#53695c", "Geologic grid")]:
            a, b, _, _, c, d = np.asarray(bounds)/1000
            ax.add_patch(plt.Rectangle((a,c), b-a, d-c, fill=False, ec=color, lw=1.8, label=label))
        iy = self.cuts["Y"]
        ax.plot(g.axes[0]/1000, self.data.public["surface_z"][:, iy]/1000, color="#658d8e", label="Geologic surface")
        ax.hlines(s["plane_z_m"]/1000, *np.array(g.bounds[:2])/1000, color="#824927", ls=":", label="Survey plane")
        ax.set(xlabel="X (km)", ylabel="Elevation (km)", aspect="equal",
               xlim=np.asarray(absorbing[:2])/1000+[-.2,.2], ylim=np.asarray(absorbing[4:])/1000+[-.2,.3])
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.14), ncol=2)
        self.publish("F06_computational_domain", fig, [ax], vector=True, geological_bounds_m=g.bounds,
                     interior_bounds_m=ext.bounds, pml_outer_bounds_m=absorbing.tolist(),
                     pml_cells=s["pml_width_cells"], cut=self.cut_label("Y", g))

    def guidance_trajectory(self):
        for seed in SEEDS:
            self.context = {"seed": seed}
            original = self.data.generation(seed)
            refined = self.data.r1_seal(seed)
            updates = original["updates"]
            bounds = {name: sum(list(updates.values())[:i]) for i, name in enumerate(updates)}
            timeline, samples = [], {}
            for row in original["candidates"]:
                name = row["name"]
                total = 0 if name == "A" else bounds[name.split("_")[0]] + int(name.rsplit("step", 1)[1])
                label = "B30" if name == original["chosen"]["name"] else name.replace("_step", " · ")
                samples[label] = self.data.model(seed, label if label in ("A", "B30") else name)
                timeline.append({"candidate": name, "display": label, "stage30_updates": total,
                                 "selected_stage30": name == original["chosen"]["name"]})
            samples["R1"] = self.data.model(seed, "R1")
            total = int(sum(updates.values()))
            context = {"timeline": [*timeline, {"candidate": refined["selected"], "display": "R1",
                        "r1_added_attempts": refined["added_attempts"], "r1_added_acceptances": refined["accepted_updates"],
                        "selected_r1": True, "cumulative_attempts": total+refined["added_attempts"]}]}
            labels = {k: v["effective"] for k, v in samples.items()}
            self.sections(f"F08_guidance_trajectory_seed{seed}_sections", labels, **context)
            self.sections(f"F08_guidance_trajectory_seed{seed}_Vp", {k: v["vp"] for k, v in samples.items()},
                          continuous=True, limits=self.vp_limits(), **context)
            if seed == 42:
                self.categorical(f"F08_guidance_trajectory_seed{seed}_3d", labels, **context)
                self.categorical(f"F08_guidance_trajectory_seed{seed}_target", labels, target=int(self.data.truth["target_raw_id"]),
                                 **context)
            added, accepted = 0, 0
            base = self.data.model(seed, "B30")
            continuation = {"B30": base["effective"]}
            continued_vp = {"B30": base["vp"]}
            blocks = [{"phase": "B30", "cumulative_attempts": total, "r1_accepted": 0}]
            for block in refined["blocks"]:
                added += block["attempts"]
                accepted += block["accepted"]
                arm = block["block"]
                selected = block["sha256"] == refined["sha256"]
                label = f"{arm} · selected" if selected else arm
                state = self.data.model(seed, arm)
                continuation[label] = state["effective"]
                continued_vp[label] = state["vp"]
                blocks.append({"phase": arm, "phase_status": block["status"], "cumulative_attempts": total+added,
                               "r1_accepted": accepted, "selected": selected})
            if not any(r.get("selected") for r in blocks):
                continuation["Selected"] = samples["R1"]["effective"]
                continued_vp["Selected"] = samples["R1"]["vp"]
            self.sections(f"F08_R1_continuation_seed{seed}", continuation, timeline=blocks)
            self.sections(f"F08_R1_continuation_seed{seed}_Vp", continued_vp, continuous=True,
                          limits=self.vp_limits(), timeline=blocks)
            self.categorical(f"F08_R1_continuation_seed{seed}_3d", continuation, timeline=blocks)
            self.data.verification[f"F08_seed{seed}"] = {**context, "continuation": blocks}

    def geology_comparison(self):
        geom, truth = self.geometry, self.data.truth
        target = int(truth["target_raw_id"])
        for seed in SEEDS:
            self.context = {"seed": seed, "target_raw_id": target}
            values = {"Truth": truth["raw"], **{n: self.data.model(seed, n)["effective"] for n in ("A", "B30", "R1")}}
            prefix = f"F09_seed{seed}"
            self.categorical(prefix+"_geology_3d", values)
            self.categorical(prefix+"_geology_cutaway", values, cut=True)
            self.sections(prefix+"_sections", values, axes=("Y", "X", "Z"))
            meta = {"target_voxels": {n: int((v == target).sum()) for n, v in values.items()},
                    "voxel_filter": "none"}
            self.categorical(prefix+"_target_3d", values, target=target, **meta)
            if seed == 42:
                short = {name: values[name] for name in ("Truth", "A", "R1")}
                self.categorical(prefix+"_presentation", short, group="presentation",
                                 pure_names=[f"F09_seed42_{k}" for k in short], model_descriptions=MODELS)
                self.interface_overlay(prefix, values, target)
                self.error_map(prefix, values)

    def interface_overlay(self, prefix, values, target):
        g = self.geometry
        geometry = {k: target_geometry(v, g, target, support=self.data.support) for k, v in values.items()}
        axis, index = "Y", self.cuts["Y"]
        x = g.axes[0] / 1000
        fig, grid = plate(3)
        for ax, name in zip(grid[0], ("A", "B30", "R1")):
            for label, color, width in (("Truth", "#25394a", 1.7), (name, "#ae613d", 1.2)):
                item = geometry[label]
                for term, style in (("upper_outer_m", "-"), ("lower_outer_m", "--")):
                    raw = np.where(item["single_interval"], item[term], np.nan)
                    ax.plot(x, raw[:, index]/1000, linestyle=style, color=color, lw=width, alpha=.8)
                multi = item["segments"][:, index] > 1
                ax.scatter(x[multi], np.full(int(multi.sum()), g.axes[2][0]/1000), marker="|", color=color, s=15)
            ax.set(xlabel="X (km)", ylabel="Elevation (km)", xlim=(x[0],x[-1]),
                   ylim=np.asarray(g.bounds[4:])/1000+[-.12,.04])
            ax.set_title(name)
        fig.legend(handles=[Line2D([], [], color="#25394a", label="Reference"), Line2D([], [], color="#ae613d", label="Prediction"),
                            Line2D([], [], color="#576473", ls="--", label="Lower interface"),
                            Line2D([], [], color="#576473", marker="|", ls="", label="Multiple intervals")],
                   loc="outside lower center", ncol=4)
        self.publish(prefix+"_interface_overlay", fig, grid.ravel(), cut=self.cut_label(axis, g), units="km",
                     interface="Stage30-R target_geometry outer voxel faces; lines restricted to single-interval columns",
                     absent_columns={k: int((~v["present"]).sum()) for k, v in geometry.items()},
                     multiple_intervals={k: int((v["segments"] > 1).sum()) for k, v in geometry.items()})
        lookup = self.out / "derived" / f"{prefix}_interfaces.npz"
        atomic(lookup, lambda p: np.savez_compressed(p, **{f"{k}_{n}": a for k,v in geometry.items()
                                                          for n,a in v.items() if isinstance(a,np.ndarray)}))
        self.records[prefix+"_interface_overlay"]["derived"] = {"file": str(lookup), "sha256": file_digest(lookup)}

    def error_map(self, prefix, values):
        g, index = self.geometry, self.cuts["Y"]
        unknown = self.data.support & ~self.data.known
        fig, grid = plate(3)
        for ax, name in zip(grid[0], ("A", "B30", "R1")):
            arr = np.where(unknown, values[name] != values["Truth"], np.nan)
            plot_section(VolumeData(arr, "continuous"), g, "Y", index, self.style, ax=ax,
                         cmap=ListedColormap(["#b9d5d3", "#ae4e36"]), vmin=0, vmax=1)
            ax.set_title(name)
        fig.legend(handles=[Patch(color=c, label=t) for c,t in [("#b9d5d3","Correct"),
                            ("#ae4e36","Incorrect"),("#ffffff","Outside U")]], loc="outside lower center", ncol=3)
        self.publish(prefix+"_error_map", fig, grid.ravel(), cut=self.cut_label("Y", g), domain="U = S & ~M0")

    def gather_plate(self, name, rows, survey, shot, time, *, group="standard", scale=None, **metadata):
        sid = survey.shot_index(shot)
        idx = survey.line(shot, "X")
        source = survey.source_xyz_m[sid]
        xyz = survey.receiver_xyz_m[idx]
        valid = survey.valid[sid, idx]
        scale = scale or apply_limits([arr[idx][valid] for arr in rows.values()], symmetric=True,
                                      percentile=self.preset["gather_clip_percentile"])
        fig, grid = plate(len(rows), width=3.0, height=3.15)
        spec = DisplaySpec(limits=(scale["vmin"], scale["vmax"]))
        for ax, (model, arr) in zip(grid[0], rows.items()):
            data = GatherData(arr[idx], time, xyz[:, 0] - source[0], valid, shot, survey.receiver_ids[idx], "X")
            image = plot_shot_gather(data, self.style, display=spec, ax=ax, annotate_excluded=False)
            ax.set(xlabel="Signed X offset (km)", title=model)
        fig.colorbar(image, ax=list(grid[0]), label="Amplitude (code units)", shrink=.80, extend=scale["extend"])
        self.publish(name, fig, grid.ravel(), group=group, models=list(rows), cut="X receiver line nearest source Y",
                     color_limits=scale, units="s, km, Deepwave code units", actual_receiver_xyz_m=xyz.tolist(),
                     included_receivers=valid.tolist(), receiver_ids=survey.receiver_ids[idx].tolist(),
                     source_xyz_m=source.tolist(), offset_rule="receiver X minus source X; fixed cross-line Y",
                     time_s=[float(time[0]), float(time[-1])], shot_id=shot, **metadata)
        return scale

    def seismic_comparison(self):
        survey, time = self.survey(), self.data.adapter.time_s
        band = DataBands(len(time), self.data.adapter.sampling["record_dt_s"], self.data.config["misfit"])
        self.data.json(ROBUST / "evaluation/R1.json", "Stage30-R1")
        for seed, split, shot in [(42,"train",0),(42,"heldout",1),(142,"heldout",1)]:
            context = {"seed": seed, "split": split, "shot_id": shot,
                       "band": "F", "band_corners_hz": self.data.config["misfit"]["full_band_half_cosine_corners_hz"]}
            self.context = context
            assert shot in (survey.train_ids if split == "train" else survey.heldout_ids)
            folder = self.data.root_for(seed)
            obs_file = "train" if split == "train" else "heldout/heldout"
            obs = self.data.npz(self.data.root / f"observations/{obs_file}.npz")
            slot, = np.flatnonzero(obs["shots"] == shot)
            if "receiver_mask" in obs:
                np.testing.assert_array_equal(obs["receiver_mask"][slot], survey.valid[shot])
            r1_keys = {n: f"seed{seed}_{split}_{n}" for n in ("Observed", "A", "B30", "R1")}
            r1_export = self.data.npz(ROBUST / "evaluation/R1_predictions.npz", "Stage30-R1",
                                      keys=[f"{split}_shots", *r1_keys.values()])
            np.testing.assert_array_equal(r1_export[f"{split}_shots"], obs["shots"])
            archived = {name: r1_export[key][slot] for name, key in r1_keys.items()}
            np.testing.assert_array_equal(archived["Observed"], obs["noisy"][slot])
            if split == "train":
                for name in ("A", "B30", "R1"):
                    saved = self.data.model(seed, name) if name != "A" else None
                    if name == "A":
                        saved = self.data.pt(folder / "guided/candidates/A.pt")
                    np.testing.assert_array_equal(archived[name], saved["train_predictions"][slot])
            else:
                sealed_held = self.data.npz(folder / "evaluation/heldout_hard_predictions.npz")
                for name, key in (("A","A"),("B30","B")):
                    np.testing.assert_array_equal(archived[name], sealed_held[key][slot])
            assert all(array.shape == (len(survey.receiver_ids), len(time)) for array in archived.values())
            filtered = {name: band.filter(torch.from_numpy(np.ascontiguousarray(arr)), "F").numpy()
                        for name, arr in archived.items()}
            stamp = f"F10_seed{seed}_{split}_shot{shot:02}"
            amplitude_scale = self.gather_plate(stamp+"_gathers", filtered, survey, shot, time)
            self.receiver_plane(stamp, filtered, survey, shot, time)
            self.gather_plate(stamp+"_residuals", {f"{k} − Observed": v-filtered["Observed"]
                              for k,v in filtered.items() if k != "Observed"}, survey, shot, time)
            line = survey.line(shot, "X")
            ids = trace_indices(survey, shot, line)
            fig, grid = plate(len(ids), width=3.75, height=2.95)
            for ax, receiver in zip(grid[0], ids):
                plot_trace_comparison({n: r[receiver] for n, r in filtered.items()}, time, self.style, ax=ax)
                rx, ry, _ = survey.receiver_xyz_m[receiver] / 1000
                ax.set_title(f"Receiver {receiver} · X {rx:+.2f}, Y {ry:+.2f} km")
            handles, labels = grid[0,0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncol=4)
            self.publish(stamp+"_traces", fig, grid.ravel(), vector=True, units="s, Deepwave code units",
                         receiver_ids=ids, receiver_xyz_m=survey.receiver_xyz_m[ids].tolist())
            if seed == 42:
                self.gather_plate(stamp+"_presentation", {k: filtered[k] for k in ("Observed","A","R1")},
                                  survey, shot, time, group="presentation", scale=amplitude_scale)
            valid = survey.valid[shot]
            rel = {n: float(np.linalg.norm((v-filtered["Observed"])[valid].astype(np.float64)) /
                            np.linalg.norm(filtered["Observed"][valid].astype(np.float64)))
                   for n,v in filtered.items() if n != "Observed"}
            self.data.verification[stamp] = {**context, "observation_matches_original_seal": True,
                                             "prediction_checks": "Stage30 h archive and sealed train/held-out records",
                                             "valid_receivers": int(valid.sum()), "full_shot_relative_l2_vs_noisy_F": rel}
            lookup = self.out / "derived" / f"{stamp}.npz"
            atomic(lookup, lambda p: np.savez_compressed(p, **filtered, time_s=time, valid=valid,
                                                          receiver_xyz_m=survey.receiver_xyz_m, line_ids=line,
                                                          source_xyz_m=survey.source_xyz_m[shot]))
            for name, row in self.records.items():
                if name.startswith(stamp):
                    row["derived"] = {"file": str(lookup), "sha256": file_digest(lookup)}

    def receiver_plane(self, stamp, rows, survey, shot, time):
        k = int(np.argmin(abs(time - 3.2)))
        xyz = survey.receiver_xyz_m
        x, y = np.unique(xyz[:,0]), np.unique(xyz[:,1])
        i, j = np.searchsorted(x, xyz[:,0]), np.searchsorted(y, xyz[:,1])
        assert len(x)*len(y) == len(xyz) and len(np.unique(np.column_stack((i,j)),axis=0))==len(xyz)
        valid = survey.valid[shot]
        arrays = {}
        for name, arr in rows.items():
            image = np.full((len(x),len(y)), np.nan)
            image[i[valid],j[valid]] = arr[valid,k]
            arrays[name] = image
        scale = apply_limits(list(arrays.values()), symmetric=True, percentile=99.5)
        fig, grid = plate(len(rows), height=3.15)
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#e2e6ea")
        for ax, (name, image) in zip(grid[0], arrays.items()):
            im = ax.pcolormesh(sample_edges(x/1000),sample_edges(y/1000),image.T, cmap=cmap,
                               vmin=scale["vmin"],vmax=scale["vmax"],rasterized=True)
            ax.set(xlabel="X (km)",ylabel="Y (km)",title=name,aspect="equal")
        fig.colorbar(im,ax=list(grid[0]),label="Amplitude (code units)",shrink=.8,extend=scale["extend"])
        self.publish(stamp+"_receiver_plane",fig,grid.ravel(),group="supplemental",sample_time_s=float(time[k]),
                     record_index=k,units="km, Deepwave code units",color_limits=scale,models=list(rows),
                     receiver_plane_elevation_m=float(xyz[0,2]))

    def fwi_comparison(self):
        root = self.data.root
        truth = self.data.truth["vp"]
        initial = self.data.npz(root / "public/velocity_background.npz")["vp"]
        a, r1 = (self.data.model(42, i)["vp"] for i in ("A", "R1"))
        old = self.data.json(root / "INVERSION_SEALED.json")
        refined = self.data.json(ROBUST / "R1/FWI_SEALED.json", "Stage30-R1 FWI")
        old_fwi = self.data.pt(root / old["path"])["vp"]
        refinement = self.data.pt(ROBUST / refined["asset"], "Stage30-R1 FWI")["vp"]
        cases = [
            ("F11_fwi_velocity_comparison", {"True Vp":truth, "Initial Vp":initial, "Stage30 FWI":old_fwi}),
            ("F11_dflow_velocity_comparison", {"True Vp":truth, "A hard Vp":a, "R1 hard Vp":r1}),
            ("F11_fwi_vs_dflow", {"True Vp":truth, "R1 FWI · continuous":refinement, "R1 Flow · hard lookup":r1}),
        ]
        for name, rows in cases:
            self.sections(name, rows, axes=("Y","X"), continuous=True, limits=self.vp_limits(),
                          seed=42, comparison_scope="Independent FWI and Flow with different parameterizations")

    def flow_trajectory(self):
        from .compute import flow_result

        g = self.geometry
        rows, receipt = flow_result(self.data, self.out, 42, self.device, render_only=self.render_only, trajectory=True)
        steps = rows["step"].tolist()
        main = (0, 8, 16, 24, 32)
        names = {k: f"k={k} · t={k/32:g}" for k in steps}
        self.context = {"seed": 42, "source": "Archived Stage30 A source", "time_definition": "projected state k/N",
                        "steps": steps, "early_states": "Intermediate Flow-state decoding",
                        "trajectory_sha256": receipt["sha256"]}
        for kind, suffix in (("effective", ""), ("raw", "_raw")):
            values = {names[k]: rows[kind][steps.index(k)] for k in main}
            self.sections("F03_flow_trajectory_sections"+suffix, values, representation=kind)
            self.categorical("F03_flow_trajectory_3d"+suffix, values, representation=kind,
                             pure_names=[f"F03_step{k:02d}{suffix}" for k in main])
            for k in steps:
                a = rows[kind][steps.index(k)]
                self.sections(f"F03_step{k:02d}{suffix}_section", {names[k]:a}, representation=kind,
                              group="supplemental")
                if k not in main:
                    im, _ = render_geology(VolumeData(a, "categorical"), g, self.style, self.view)
                    panel = self.pure(f"F03_step{k:02d}{suffix}", im)
                    self.records[f"F03_step{k:02d}{suffix}_section"]["pure_panels"] = [panel]
        channel = rows["state"][:, 0, 0]
        scale = apply_limits([a[:, self.cuts["Y"], :] for a in channel], symmetric=True, percentile=99.5)
        self.sections("F03_flow_trajectory_features", {names[k]:channel[steps.index(k)] for k in main},
                      continuous=True, limits=(scale["vmin"], scale["vmax"]), cmap="RdBu_r",
                      unit="Embedding channel 0 · model units", color_scale_policy=scale, feature_channel=0)

    def realizations(self):
        from .compute import flow_result

        values = {f"Seed {seed}": self.data.model(seed, "A")["effective"] for seed in SEEDS}
        for seed in self.new_seeds:
            new, _ = flow_result(self.data, self.out, seed, self.device, render_only=self.render_only)
            values[f"Seed {seed}"] = new["effective"]
        self.context = {"seeds": [*SEEDS, *self.new_seeds], "geometry": "Stage30 common public conditions",
                        "selection": "predeclared seeds; all successful seeds retained"}
        self.sections("F04_realizations_sections", values)
        self.categorical("F04_realizations_3d", values, pure_names=[f"F04_seed{k}" for k in (*SEEDS, *self.new_seeds)])

    def samples(self):
        from .assets import CASES

        names = ("Lopolith · sills", "Sills · normal fault", "Markov strata · cut and fill",
                 "Basement · faulting", "Tilted strata · reverse fault")
        g = self.geometry
        values, descriptors = {}, []
        for label, path in zip(names, sorted(CASES.glob("fullgeo_case*/manifest.json"))):
            record = self.data.json(path, "Historical Full StructuralGeo Benchmark")
            tensor = self.data.pt(path.parent / "truth/true_model.pt", "Historical Full StructuralGeo Benchmark")
            a = tensor.squeeze()
            np.testing.assert_array_equal(a, a.astype(np.int8))
            assert a.shape == g.shape and np.min(a) >= -1 and np.max(a) <= 13
            np.testing.assert_allclose(np.array(record["bounds"]).ravel(), g.bounds, rtol=0, atol=1e-8)
            values[label] = a.astype(np.int8)
            descriptors.append({"case": path.parent.name, "events": record["event_subtypes"], "panel_title": label})
        self.context = {"cases": descriptors, "provenance": "Historical Full StructuralGeo benchmark, native models"}
        self.categorical("F01_geological_samples", values, representation="raw",
                         pure_names=[f"F01_sample_{i:02}" for i in range(1, len(values)+1)])

    def wave_planes(self, name, snaps, times, geom, shot_xyz, *, overlay=None, plane_y=None, **meta):
        iy = int(np.argmin(abs(geom.axes[1] - (shot_xyz[1] if plane_y is None else plane_y))))
        x, _, z = geom.axes
        xy = [g/1000 for g in geom.edges]
        sections = [snap[:, iy, :] for snap in snaps]
        scale = apply_limits(sections, symmetric=True, percentile=99.5)
        fig, grid = plate(len(sections), width=2.95, height=3.25)
        if self.context["grid"] == "h/3":
            fig.suptitle("h/3 · Reference observation forward solve")
        elif "display_note" in meta:
            fig.suptitle("h · Later propagation on a shared late-window scale")
        else:
            fig.suptitle("h · Stage30 reference forward solve")
        for ax, section, t in zip(grid[0], sections, times):
            alpha = None
            if overlay is not None:
                vp_norm = Normalize(*self.vp_limits())
                ax.pcolormesh(xy[0], xy[2], overlay[:,iy,:].T, shading="flat", cmap="Greys",
                              norm=vp_norm, rasterized=True, alpha=.44)
                alpha = np.clip(np.abs(section.T)/scale["vmax"], 0, .85)
            im = ax.pcolormesh(xy[0], xy[2], section.T, shading="flat", cmap="RdBu_r",
                               vmin=scale["vmin"], vmax=scale["vmax"], rasterized=True, alpha=alpha)
            ax.scatter(shot_xyz[0]/1000, shot_xyz[2]/1000, c="#303e4b", s=20, marker="*", zorder=5)
            ax.set(xlabel="X (km)", ylabel="Elevation (km)", aspect="equal", title=f"{t:.2f} s")
        sm = plt.cm.ScalarMappable(norm=Normalize(scale["vmin"], scale["vmax"]), cmap="RdBu_r")
        fig.colorbar(sm, ax=list(grid[0]), label="Scalar wavefield (code units)", shrink=.78, extend=scale["extend"])
        self.publish(name, fig, grid.ravel(), color_limits=scale, fixed_y_m=float(geom.axes[1][iy]),
                     snapshots_time_s=times.tolist(), units="s, km, Deepwave code units",
                     overlay_display="opacity increases with absolute wave amplitude" if overlay is not None else None,
                     **meta)

    def wavefield(self):
        from .compute import wave_result

        g, survey = self.geometry, self.survey()
        ext, _, settings = self.physical_geometry()
        self.context = {"grid": "h/3", "observation_operator": "Stage30-R2 high-resolution observation forward solve",
                        "wavefield_domain": "expanded interior excluding PML"}
        capture = self.data.json(ROBUST / "R2/OBSERVATION_SEALED.json", "Stage30-R2 observations")["capture"]
        saved = self.data.npz(ROBUST / capture["asset"], "Stage30-R2 observations")
        folder = ROBUST / "R2/public/h_div_3"
        fine = self.data.json(folder / "GRID.json", "Stage30-R2 observations")
        config = self.data.json(folder / "SURVEY.json", "Stage30-R2 observations")
        receiver_source = self.data.npz(folder / "survey_and_mapping.npz", "Stage30-R2 observations",
                                        keys=("source_xyz_m", "source_locations"))
        shot = int(saved["shot"])
        fine_xyz = receiver_source["source_xyz_m"][shot]
        fine_snap = [depth_to_xyz(torch.from_numpy(saved[f"second_{i}"][0])).numpy() for i in (2, 3, 4, 5)]
        fine_geom = Geometry.uniform(fine_snap[0].shape, [a[0] for a in ext.axes],
                                     saved["spacing_depth_y_x_m"][::-1])
        np.testing.assert_array_equal(fine_snap[0].shape, np.asarray(fine["wave_shape_depth_y_x"])[::-1])
        np.testing.assert_allclose(saved["steps"] * config["dt_solver_s"], saved["times_s"], rtol=0, atol=1e-12)
        d, y, x = receiver_source["source_locations"][shot]
        np.testing.assert_allclose(fine_xyz, [fine_geom.axes[0][x], fine_geom.axes[1][y], fine_geom.axes[2][-1-d]],
                                   atol=1e-7, rtol=0)
        self.wave_planes("F07_wavefield_h_div_3_sequence", fine_snap, saved["times_s"], fine_geom, fine_xyz,
                         shot_id=shot, source_xyz_m=fine_xyz.tolist())
        self.data.verification["F07_h_div_3"] = {"archived": True, "source_xyz_m": fine_xyz.tolist(),
                                               "solver_dt_s": config["dt_solver_s"], "shape_depth_y_x": fine["wave_shape_depth_y_x"]}
        self.wave_orthogonal(fine_geom, fine_snap, saved["times_s"], fine_xyz,
                             name="F07_wavefield_h_div_3_3d", group="supplemental")
        del fine_snap, saved

        coarse, meta = wave_result(self.data, self.out, self.device, render_only=self.render_only)
        if coarse["velocity_xyz"].shape != ext.shape:
            raise ValueError("Captured physical grid did not match the survey extension")
        shot = int(meta["shot"])
        shot_xyz = survey.source_xyz_m[shot]
        # These time indices resolve source onset, propagation and later interaction at the actual dt.
        use = [int(np.argmin(abs(coarse["times_s"] - t))) for t in (2.0, 2.4, 3.2, 3.6)]
        snaps = [depth_to_xyz(torch.from_numpy(coarse["snapshots"][i])).numpy() for i in use]
        times = coarse["times_s"][use]
        self.context = {"grid": "h", "shot_id": shot, "source_xyz_m": shot_xyz.tolist(),
                        "wavefield_domain": "Stage30 expanded interior excluding PML",
                        "solver_dt_s": settings["solver_dt_s"], "source_nominal_delay_s": settings["delay_s"]}
        self.wave_planes("F07_wavefield_h_sequence", snaps, times, ext, shot_xyz)
        self.wave_planes("F07_wavefield_h_overlay", snaps, times, ext, shot_xyz, overlay=coarse["velocity_xyz"])
        self.wave_orthogonal(ext, snaps, times, shot_xyz)
        late = [int(np.argmin(abs(coarse["times_s"] - t))) for t in (4.0, 4.8, 5.6, 7.2)]
        tail = [depth_to_xyz(torch.from_numpy(coarse["snapshots"][i])).numpy() for i in late]
        self.wave_planes("F07_wavefield_h_late", tail, coarse["times_s"][late], ext, shot_xyz,
                         group="supplemental", display_note="Shared late-window color scale")
        self.gather_plate("F07_wavefield_h_shot_gather", {"Reference forward · clean":coarse["gather"]},
                          survey, shot, self.data.adapter.time_s, band="unfiltered",
                          observation_operator="Stage30 authoritative single-shot forward")

    def wave_orthogonal(self, geom, snaps, times, shot_xyz, *, name="F07_wavefield_h_3d", group="standard"):
        x, y, z = geom.axes
        ix, iy = [int(np.argmin(abs(a-c))) for a,c in zip((x,y), shot_xyz[:2])]
        iz = len(z)//2
        slices = [arr[:,iy,:] for arr in snaps] + [arr[ix,:,:] for arr in snaps] + [arr[:,:,iz] for arr in snaps]
        scale = apply_limits(slices, symmetric=True, percentile=99.5)
        maps = []
        for snap, t in zip(snaps, times):
            def draw(pv, plotter):
                plotter.add_mesh(pv.Box(bounds=geom.bounds).outline(), color="#637787", opacity=.35)
                for ax, k in enumerate((ix, iy, iz)):
                    arrays = list(geom.axes)
                    arrays[ax] = arrays[ax][k:k+1]
                    grids = np.meshgrid(*arrays, indexing="ij")
                    sheet = pv.StructuredGrid(*(np.squeeze(a, axis=ax) for a in grids))
                    sheet["field"] = np.take(snap,k,axis=ax).ravel(order="F")
                    plotter.add_mesh(sheet, scalars="field", cmap="RdBu_r", clim=[scale["vmin"],scale["vmax"]],
                                     show_scalar_bar=False, lighting=False)
                plotter.add_points(np.asarray([shot_xyz]), color="#263542", point_size=9)
            raster, pose = self.scene(geom, draw)
            maps.append((f"{t:.2f} s",raster,pose))
        fig, grid = plate(len(maps), width=2.95, height=3.25)
        fig.suptitle("h/3 · Reference observation forward solve" if self.context["grid"] == "h/3"
                     else "h · Stage30 reference forward solve")
        for ax, (label, raster, _) in zip(grid[0], maps):
            ax.imshow(raster)
            ax.set_axis_off()
            ax.set_title(label)
        sm = plt.cm.ScalarMappable(norm=Normalize(scale["vmin"],scale["vmax"]), cmap="RdBu_r")
        fig.colorbar(sm, ax=list(grid[0]), label="Scalar wavefield (code units)", shrink=.75, extend=scale["extend"])
        self.publish(name, fig, grid.ravel(), group=group, camera=[p for _,_,p in maps],
                     units="Deepwave code units", color_limits=scale, sections_xyz_m=[x[ix],y[iy],z[iz]],
                     snapshots_time_s=times.tolist())

    def stage28(self):
        from .assets import REPO, STAGE28

        audit = self.data.json(STAGE28 / "ASSET_AUDIT.json", "Stage28 visualization")["assets"]
        index = self.data.json(STAGE28 / "derived/INDEX.json", "Stage28 visualization")
        plot = self.data.json(STAGE28 / "figures/PLOT_MANIFEST.json", "Stage28 visualization")
        self.data.record(STAGE28 / "REPORT.md", "Stage28 visualization")
        self.data.record(STAGE28 / "figures/CAPTIONS.md", "Stage28 visualization")

        def checked(item, key="file_sha256"):
            path = REPO / item["path"]
            digest = item[key]
            self.data.inventory.checked(path, "Stage28 historical", digest)
            return self.data.pt(path, "Stage28 historical")

        def original(key):
            return checked(audit[key], "expected_file_sha256")

        # The axes and physical section are those registered by the historical plot delivery.
        registry_path = REPO / audit["Stage25/truth"]["path"]
        registry_path = next(parent / "evaluation_registry.json" for parent in registry_path.parents
                             if (parent / "evaluation_registry.json").is_file())
        old_geometry = self.data.json(registry_path, "Stage25 historical geometry")["geometry"]
        assert old_geometry["axes"] == "XYZ, increasing Z upward"
        geo = Geometry(tuple(np.linspace(a, b, n) for (a, b), n in zip(old_geometry["bounds"], old_geometry["shape"])),
                       support="cell_centers")
        np.testing.assert_allclose(geo.axes[1][plot["Y_index"]], plot["Y_m"], rtol=0, atol=1e-8)
        iy = int(plot["Y_index"])
        self.context = {"source_experiment": "Stage28 Selective, historical Laccolith seed42",
                        "seed": 42, "section_index_y": iy, "section_y_m": float(geo.axes[1][iy]),
                        "operator": "historical post-stack convolution, 25 Hz Ricker, 8 ms sampling"}
        observed = original("Stage26/observed seismic")[0,0,:,iy,:]
        t = np.asarray(plot["TWT_ms"]) / 1000
        fig, ax = plt.subplots(figsize=(5.6,3.8), layout="constrained")
        scale = apply_limits([observed], symmetric=True, percentile=99.5)
        im = ax.pcolormesh(sample_edges(geo.axes[0]/1000), sample_edges(t), observed.T,
                           cmap="RdBu_r", vmin=scale["vmin"], vmax=scale["vmax"], rasterized=True)
        ax.set(xlabel="X (km)", ylabel="Two-way time (s)", ylim=(t[-1], t[0]),
               title="Stage28 synthetic post-stack observation")
        fig.colorbar(im, ax=ax, label="Amplitude", extend=scale["extend"])
        self.publish("F12_observed_poststack", fig, [ax], group="supplemental", units="s, km, dimensionless amplitude",
                     color_limits=scale)

        def impedances(name, labels):
            fields = {caption: checked(index[key]["acoustic"])[0,0]/1e6 for caption,key in labels.items()}
            scale = apply_limits(list(fields.values()))
            fig, grid = plate(len(fields))
            for ax,(caption, arr) in zip(grid[0],fields.items()):
                im = plot_section(VolumeData(arr,"continuous"), geo,"Y",iy,self.style,ax=ax,
                                  cmap=self.style["continuous_cmap"],vmin=scale["vmin"],vmax=scale["vmax"])
                ax.set_title(caption)
            fig.colorbar(im, ax=list(grid[0]), label="Acoustic impedance (MRayl)", shrink=.8)
            self.publish(name, fig, grid.ravel(), group="supplemental", units="MRayl",
                         color_limits=scale, models=list(fields))

        impedances("F12_frontend_impedance", {"A prior":"A prior", "Nominal continuous update":"Updated x1.0"})
        labels = {name: original(f"{name} historical prediction").squeeze() for name in ("A","D","Selected")}
        for name, arr in labels.items():
            np.testing.assert_array_equal(arr, arr.astype(np.int8))
            assert arr.shape == geo.shape
        self.categorical("F12_flow_comparison", {k:v.astype(np.int8) for k,v in labels.items()},
                         geometry=geo, representation="raw", group="supplemental",
                         seismic_relative_l2={"A":1.8493,"D":4.0067,"Selected":3.0979})
        impedances("F12_final_flow_impedance", {"A hard output":"A", "D hard output":"D", "Selected hard output":"Selected"})

        regions = index["region_masks"]
        md, ms, support = [checked(regions[k]).astype(bool).squeeze() for k in ("Md","Ms","underground")]
        if np.any(ms & ~md) or np.any(md & ~support):
            raise ValueError("Stage28 candidate/retained conditions are inconsistent")
        nearest = original("Stage28/selection/nearest")[0].astype(np.int8)
        known = original("Stage28/Selected/condition/original_mask").squeeze().astype(bool)
        selected_mask = original("Stage28/Selected/condition/mask").squeeze().astype(bool)
        selected_values = original("Stage28/Selected/condition/values").squeeze().astype(np.int8)
        np.testing.assert_array_equal(selected_mask & ~known, ms)
        np.testing.assert_array_equal(selected_values[ms], nearest[ms])
        plot_class = np.where(support, nearest, -1).astype(np.int8)
        fig, ax = plt.subplots(figsize=(5.1,4), layout="constrained")
        image = plot_section(VolumeData(plot_class,"categorical"),geo,"Y",iy,self.style,ax=ax)
        ax.set_title("Nominal update · nearest log-impedance code")
        present = np.unique(plot_class[:,iy,:])
        cbar = fig.colorbar(image, ax=ax, ticks=present, shrink=.8, label="Raw lithology ID")
        cbar.ax.set_yticklabels(["Air" if k < 0 else str(k) for k in present])
        self.publish("F12_classification", fig, [ax], group="supplemental", units="raw ID",
                     classification="nearest log-impedance by historical saved 1.0× classification")

        def pseudo_scene(mask):
            label = np.where(mask, nearest, -1).astype(np.int8)
            return render_geology(VolumeData(label,"categorical"),geo,self.style,self.view,outline=True)

        full, selected = pseudo_scene(md), pseudo_scene(ms)
        self.scene_plate("F12_pseudo_wells_3d", [("Candidates",*full),("Retained",*selected)],
                         group="supplemental", candidate_voxels=int(md.sum()), retained_voxels=int(ms.sum()),
                         units="m, raw ID")
        fig,grid=plate(2)
        for ax, mask, title in zip(grid[0], (md,ms), ("Candidate voxel count", "Retained voxel count")):
            counts = mask.sum(2).astype(float)
            counts[counts==0] = np.nan
            im=ax.pcolormesh(geo.edges[0]/1000,geo.edges[1]/1000,counts.T,
                             vmin=0,vmax=int(md.sum(2).max()),cmap="PuBuGn",rasterized=True)
            ax.set(xlabel="X (km)",ylabel="Y (km)",aspect="equal",title=title)
        fig.colorbar(im,ax=list(grid[0]),label="Condition voxels per column")
        self.publish("F12_selected_conditions",fig,grid.ravel(),group="supplemental",
                     candidate_voxels=int(md.sum()),retained_voxels=int(ms.sum()),
                     units="voxel count per XY column")
