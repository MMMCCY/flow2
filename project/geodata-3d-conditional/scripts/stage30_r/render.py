"""Publication figures from sealed Stage30-R evaluation arrays via GeoViz."""

import csv
import os
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import yaml

from geoviz.adapters.stage30_r import Stage30R
from geoviz.contracts import DisplaySpec, GatherData, VolumeData
from geoviz.coordinates import vtk_grid
from geoviz.export import export_arrays, export_figure, file_digest
from geoviz.geology import class_legend, plot_section, render_geology_comparison, render_target_bodies, visible_surface
from geoviz.inversion import plot_velocity_comparison, plot_velocity_profiles
from geoviz.seismic import plot_shot_gather, plot_survey, plot_trace_comparison, trace_indices
from geoviz.styles import apply_limits, plot_context, resolve_style
from scripts.stage30.common import PROJECT, read_json, write_json


PRESETS = PROJECT / "geoviz/presets"
CAPTIONS = {
    "R01": ("原观测的 h 与 h/2 道集和背景增量。背景离散误差与候选增量误差单列。", "Original-band h and h/2 records. Background and model-increment discrepancies are separated."),
    "R02": ("相同 h/2 算子下的真值事后误差、旧网格失配与原注入噪声尺度。", "Post-seal, matched h/2 scoring against truth, with model mismatch and archived noise scales."),
    "R03": ("两个源的全训练硬目标、实际源偏移、代理饱和与分离梯度。", "Full-training hard objective, source displacement, proxy saturation and separated gradients for both starts."),
    "R04": ("连续速度和差值保持同组物理标度。R2 使用独立观测时单列。", "Continuous velocity and errors on original physical axes. R2 uses separate observation panels."),
    "R05": ("固定相机的完整体与同角切除，预测使用封存有效硬岩性。", "Full voxel surfaces and fixed cutaways under the same orthographic camera; sealed effective labels."),
    "R06": ("原未知域错分、目标体连续层厚和上下边界误差，以及同类对接触得分。", "Paired errors in U, continuous target column thickness and contacts, and category-specific interfaces."),
    "R07": ("R2 公开采集、实际波子与两个公开校准炮的跨网格背景校正。", "R2 acquisition, actual injected wavelet, and fixed public cross-grid calibration."),
    "R08": ("新观测固定炮的计算和残差，以及独立 h/3 与校正 h/2 的分开比较。", "New-data calculated gathers and residuals; independent h/3 and corrected h/2 scores shown separately."),
    "R09": ("同源增量比较，按公开地表相对深度、井距和边缘分层。", "Paired changes and stratification by public surface-relative depth, well distance and edge."),
}
COLORS = ["#3a6f94", "#1b8377", "#bd603e", "#785a83", "#587c4c"]
METHODS = {"Old FWI": ["#45748b", "--"], "R1 FWI": ["#9d4b37", "-."], "R2 FWI": ["#137a69", ":"],
           "h": ["#46566b", "-"], "h/2": ["#b05e46", "--"], "h/3": ["#19816e", "-."],
           "Observed": ["#333740", "-"], "Independent": ["#137a69", "--"],
           "Corrected": ["#b05e46", "-."], "Calculated": ["#326e96", "--"]}


def fixed_layout(style, rows, cols, height=1.9):
    fig, raw = plt.subplots(rows, cols, figsize=(style["double_width_mm"]/25.4, height*rows), squeeze=False, layout="constrained")
    return fig, list(raw.ravel())


def panel_letters(axes):
    for i, ax in enumerate(axes):
        ax.text(.025, .965, f"({chr(97+i)})", transform=ax.transAxes, va="top", ha="left",
                fontsize=9, zorder=15, bbox={"facecolor":"white","edgecolor":"none","pad":.35,"alpha":.8})


def scale_3d(ax, pose, width_m=1000):
    w,h = pose["viewport_px"]
    fraction = width_m * h / (2 * pose["parallel_scale_m"] * w)
    ax.plot([.69,.69+fraction], [.09,.09], transform=ax.transAxes, lw=1.05, color="#27313a")
    ax.text(.69+fraction/2,.11,"1 km",transform=ax.transAxes, fontsize=8, ha="center", va="bottom")


def setup_style():
    style = resolve_style(yaml.safe_load((PRESETS/"paper_v1.yaml").read_text()))
    style["methods"].update(METHODS)
    return style, yaml.safe_load((PRESETS/"stage30_r_v1.yaml").read_text())


def gather(row, survey, shot, axis, time):
    idx = survey.line(shot, axis)
    shape = survey.shot_index(shot)
    return GatherData(row[idx], time, survey.receiver_xyz_m[idx,"XY".index(axis)], survey.valid[shape, idx],
                      shot, survey.receiver_ids[idx], axis)


def wave_plate(style, preset, survey, shot, time, groups, *, shared_rows=False):
    cols = max(len(group) for group in groups)
    fig, axs = fixed_layout(style, len(groups), cols, 2.65)
    scales, ids = [], {}
    grouped_gathers = [[gather(array, survey, shot, "X", time) for _, array in group] for group in groups]

    def scale_kind(title):
        return "error" if any(word in title for word in ("Residual", "error", "minus")) else "normal"

    shared_scales = {}
    if shared_rows:
        for kind in ("normal", "error"):
            values = [data.amplitudes[data.valid] for group, ready in zip(groups, grouped_gathers)
                      for (title, _), data in zip(group, ready) if scale_kind(title) == kind]
            if values:
                shared_scales[kind] = apply_limits(values, symmetric=True, percentile=preset["gather_clip_percentile"])
    for row, group in enumerate(groups):
        for axis in ("X",):
            gathers = grouped_gathers[row]
            scales_by_group = {}
            for col, (title, _) in enumerate(group):
                kind = scale_kind(title)
                scales_by_group.setdefault(kind, []).append(col)
            for kind, columns in scales_by_group.items():
                subset = [gathers[j] for j in columns]
                bounds = shared_scales.get(kind) or apply_limits([x.amplitudes[x.valid] for x in subset], symmetric=True,
                                                                  percentile=preset["gather_clip_percentile"])
                assigned = []
                for j in columns:
                    ax = axs[row*cols+j]
                    disp = DisplaySpec(limits=(bounds["vmin"],bounds["vmax"]))
                    shown = plot_shot_gather(gathers[j],style,display=disp,ax=ax,annotate_excluded=True)
                    ax.set_title(group[j][0])
                    assigned.append(ax)
                fig.colorbar(shown,ax=assigned,label="Amplitude (code units)",shrink=.80,extend=bounds["extend"])
                scales.append({"row":row,"kind":kind,"columns":columns,**bounds})
            ids[axis] = gathers[0].receiver_ids.tolist()
        for col in range(len(group),cols):
            axs[row*cols+col].set_visible(False)
    return fig,[axis for axis in axs if axis.get_visible()], {"shot_id":int(shot),"lines":ids,"scales":scales,"time_s":[float(time[0]),float(time[-1])],
                                                              "receiver_axis":"X","display_transform":"fixed percentile clip, no AGC"}


class Plates:
    def __init__(self, adapter, style, preset, output, selected=None):
        self.adapter, self.style, self.preset, self.output = adapter, style, preset, output
        self.selected, self.records = selected, {}
        self.output.mkdir(parents=True, exist_ok=True)

    def wants(self, family):
        return self.selected is None or family in self.selected

    def publish(self, name, fig, axes, context=None, diagnostic=False, vector=False):
        family = name[:3]
        path = self.output / ("diagnostic" if diagnostic else "paper") / name
        panel_letters(axes)
        meta = {"path": str(path.relative_to(self.output)), "id": family, "status": "RENDERED", **(context or {})}
        data = export_figure(fig, path, self.style, meta, panel_axes=axes, panel_dir=self.output/"panels", vector=vector)
        self.records.setdefault(family, []).append(data)
        plt.close(fig)

    def unavailable(self, family, reason):
        self.records.setdefault(family, []).append({"status":"UNAVAILABLE","reason":reason})

    def r0(self):
        data = self.adapter
        if not self.wants("R01") and not self.wants("R02"):
            return
        seal = data.load("R0/SEALED.json")
        if not seal.get("selected_shots"):
            for family in ("R01","R02"):
                self.unavailable(family, seal["status"])
            return
        raw = data.load("R0/display_gathers.npz")
        survey, time = data.parent.survey, data.parent.time_s
        for shot in (seal["plan"]["train"][0], seal["plan"]["heldout"][0]):
            tag = f"True_shot{shot:02}_"
            groups = [
                [("h",raw[tag+"coarse"]),("h/2",raw[tag+"fine"]),
                 ("Background error",raw[tag+"background_error"])],
                [("h increment",raw[tag+"coarse_delta"]),("h/2 increment",raw[tag+"fine_delta"]),
                 ("Increment error",raw[tag+"increment_error"])]]
            if self.wants("R01"):
                fig,axes,meta = wave_plate(self.style,self.preset,survey,shot,time,groups)
                self.publish(f"R01_shot{shot:02}",fig,axes,meta)
        if not self.wants("R02"):
            return
        aggregate = [row for row in seal["aggregate"] if row["band"]=="F" and row["set"]=="heldout"]
        fig,axs = fixed_layout(self.style,1,2,2.5)
        for i,seed in enumerate((42,142)):
            cases = [next(row for row in aggregate if row["model"]==f"seed{seed}_{method}") for method in ("A","B30","R1")]
            axs[0].plot(["A","B30","R1"],[row["R_f_clean"] for row in cases],".-",color=COLORS[i],label=f"Seed {seed}")
            axs[1].plot(["A","B30","R1"],[row["increment_error_vs_noise"] for row in cases],".-",color=COLORS[i],label=f"Seed {seed}")
        axs[0].set_ylabel("Fine clean error R")
        axs[1].set_ylabel("Increment mismatch / noise")
        axs[0].legend()
        self.publish("R02_fine_scores",fig,axs,{"band":"F","split":"heldout","shots":seal["plan"]["heldout"]},vector=True)
        spectra = data.load("R0/spectra.npz")
        tag = f"True_shot{seal['plan']['train'][0]:02}_increment_"
        fig,axs = fixed_layout(self.style,1,2,2.35)
        frequency = spectra[tag+"freq_hz"]
        keep = (frequency>=.5)&(frequency<=5.)
        for key,color,label in (("fin_energy",COLORS[0],"h/2"),("coarse_energy",COLORS[1],"h"),("error_energy",COLORS[2],"Difference")):
            axs[0].plot(frequency[keep],np.sqrt(spectra[tag+key][keep]),color=color,label=label)
        axs[0].legend()
        axs[1].plot(frequency[keep],spectra[tag+"phase_rms_rad"][keep],color=COLORS[0])
        axs[0].set_ylabel("Aggregate spectrum (code units)")
        axs[1].set_ylabel("Cross-spectral phase RMS (rad)")
        for ax in axs:
            ax.set_xlabel("Frequency (Hz)")
        self.publish("R02_increment_spectrum",fig,axs,diagnostic=True,vector=True)

    def convergence(self):
        if not self.wants("R03"):
            return
        fig,axs = fixed_layout(self.style,2,2,1.85)
        for index,(seed,record) in enumerate(self.adapter.r1["seeds"].items()):
            initial = self.adapter.load(f"R1/seed{seed}/initial.json")
            rows = [row for block in record["blocks"] for row in block["history"]]
            attempts = [row["cumulative_attempt"] for row in rows]
            for i,(title,key) in enumerate((("Hard training objective","total_hard"),("Source RMS shift","source_rms_shift"),
                                             ("qmax ≥ 0.99 fraction","q_max_ge_0p99_fraction"),("Source data VJP RMS","source_data_gradient_rms"))):
                start = [initial["B30"]["total_hard"]] if i==0 else ([initial["source_rms_shift"]] if i==1 else [])
                x = [24,*attempts] if start else attempts
                axs[i].plot(x,[*start,*[row[key] for row in rows]],color=COLORS[index],label=f"Seed {seed}",
                            linestyle="-" if index==0 else "--")
                axs[i].set(xlabel="Cumulative attempt",ylabel=title)
        axs[0].set_yscale("log")
        axs[3].set_yscale("log")
        axs[0].legend()
        self.publish("R03_continuation",fig,axs,{"old_attempts":24},diagnostic=True,vector=True)

    def velocity(self):
        if not self.wants("R04"):
            return
        a = self.adapter
        g, support = a.parent.geometry,a.parent.condition.support
        velocity = a.velocities
        comparisons = [("old_observations", {k:v for k,v in velocity.items() if k!="R2 FWI"})]
        if "R2 FWI" in velocity:
            comparisons.append(("new_observations",{k:v for k,v in velocity.items() if k!="Old FWI"}))
        limits_all = apply_limits([(item.values/1000.)[support] for item in velocity.values()])
        difference_all = apply_limits([(item.values.astype(float)-velocity["True"].values)[support]/1000.
                                       for key,item in velocity.items() if key!="True"],symmetric=True)
        for label, models in comparisons:
            for axis,index in zip("XYZ",self.preset["section_index_xyz"]):
                fig,axs,_ = plot_velocity_comparison(models,g,[(axis,index)],self.style,support=support)
                for ax in axs:
                    obj = (list(ax.collections)+list(ax.images))[0]
                    obj.set_clim(limits_all["vmin"],limits_all["vmax"])
                self.publish(f"R04_{label}_{axis}",fig,axs,{"axis":axis,"index":index,"limits":limits_all,"observation_group":label})
                if self.selected is not None:
                    return
                errors = {name+" − True":VolumeData(field.values.astype(float)-velocity["True"].values,"continuous","m/s")
                          for name,field in models.items() if name!="True"}
                fig,axs,_ = plot_velocity_comparison(errors,g,[(axis,index)],self.style,support=support,difference=True)
                for ax in axs:
                    obj = (list(ax.collections)+list(ax.images))[0]
                    obj.set_clim(difference_all["vmin"],difference_all["vmax"])
                self.publish(f"R04_{label}_{axis}_errors",fig,axs,{"axis":axis,"index":index,"limits":difference_all,
                             "display_difference_fields":[*errors]},diagnostic=True)
            positions = [tuple(x) for x in self.preset["fixed_profiles_xy"] if tuple(x) not in set(map(tuple,a.parent.condition.well_xy))]
            fig,axs,limit = plot_velocity_profiles(models,g,positions,self.style,support=support)
            for ax in axs:
                ax.set_xlim(limits_all["vmin"],limits_all["vmax"])
            self.publish(f"R04_{label}_profiles",fig,axs,{"profile_indices":positions,"limits":limits_all},vector=True)

    def reconstruction(self):
        if not self.wants("R05"):
            return
        a, view = self.adapter,self.preset["view"]
        model_by_seed = {seed:a.models(seed) for seed in self.preset["seeds"]}
        union = [field for model in model_by_seed.values() for field in model.values()]
        target = int(a.parent.truth["target_raw_id"])
        for seed,models in model_by_seed.items():
            for key,selected in (("history",{k:models[k] for k in ("True","A","B30")}),
                                 ("continuation",{k:v for k,v in models.items() if k in ("True","R1","R2")})):
                fig,axs,cameras = render_geology_comparison(selected,a.parent.geometry,self.style,view)
                for legend in list(fig.legends):
                    legend.remove()
                class_legend(fig,self.style,union)
                scale_3d(axs[0],cameras[0])
                self.publish(f"R05_seed{seed}_{key}",fig,axs,{"seed":seed,"camera":cameras,"models":list(selected),
                             "geology_bounds_m":list(a.parent.geometry.bounds),"category_union":sorted(set(int(x) for v in union for x in np.unique(v.values)))})
                if self.selected is not None:
                    return
            selected = {k:v for k,v in models.items() if k!="A"}
            fig,axs,cameras = render_target_bodies(selected,a.parent.geometry,target,self.style,view,condition=a.parent.condition)
            scale_3d(axs[0],cameras[0])
            self.publish(f"R05_seed{seed}_targets",fig,axs,{"seed":seed,"camera":cameras,"target_raw_id":target})

    def structure(self):
        if not self.wants("R06"):
            return
        a = self.adapter
        g, arrays = a.parent.geometry, a.geology
        change_colors = ["#e8e8e7","#147b6b","#c75e45","#73567b"]
        labels = ["Both correct","Corrected","New error","Still wrong"]
        cm = ListedColormap(change_colors)
        norm = BoundaryNorm(np.arange(-.5,4.5), cm.N)
        for seed in self.preset["seeds"]:
            for before,after in (("B30","R1"),("R1","R2")):
                key = f"seed{seed}_{before}_{after}_changes"
                if key not in arrays:
                    continue
                fig, axs = fixed_layout(self.style,1,3,2.25)
                for axis,index,ax in zip("XYZ",self.preset["section_index_xyz"],axs):
                    data = np.where(arrays[key]>=0,arrays[key],np.nan)
                    plot_section(VolumeData(data,"continuous"),g,axis,index,self.style,ax=ax,cmap=cm,norm=norm)
                    ax.set_title(axis+" fixed axis")
                fig.legend(handles=[Patch(facecolor=c,label=t) for c,t in zip(change_colors,labels)],
                           loc="outside lower center",ncol=4)
                self.publish(f"R06_seed{seed}_{before}_{after}_errors",fig,axs,{"seed":seed,"domain":"U","pair":[before,after]})
                truth_prefix = "truth_target_"
                prefix = f"seed{seed}_{after}_effective_target_"
                fig, axs = fixed_layout(self.style,1,3,2.35)
                names = ("total_thickness_m","upper_outer_m","lower_outer_m")
                good = arrays[truth_prefix+"single_interval"] & arrays[prefix+"single_interval"]
                changes = [np.where(good,arrays[prefix+field]-arrays[truth_prefix+field],np.nan) for field in names]
                lim = apply_limits(changes,symmetric=True)
                for ax,field,desc in zip(axs,changes,("Thickness","Upper elevation","Lower elevation")):
                    im = ax.pcolormesh(g.edges[0]/1000.,g.edges[1]/1000.,field.T,rasterized=True,
                                       cmap=self.style["difference_cmap"],vmin=lim["vmin"],vmax=lim["vmax"])
                    ax.set(xlabel="X (km)",ylabel="Y (km)",title=desc,aspect="equal")
                fig.colorbar(im,ax=axs,label="Model − True (m)",shrink=.75)
                self.publish(f"R06_seed{seed}_{after}_geometry",fig,axs,{"seed":seed,"continuous_common_columns":int(good.sum()),"limits":lim})
        label = "R2" if "seeds" in a.r2 else "R1"
        table = list(csv.DictReader(a.load(f"evaluation/{label}_contact_pairs.csv").splitlines()))
        for seed in self.preset["seeds"]:
            current = [row for row in table if row["seed"]==str(seed) and row["representation"]=="effective"
                       and int(row["truth_faces"])>0 and row["boundary_f1"]]
            fig,axs = fixed_layout(self.style,1,2,2.7)
            for j,arm in enumerate(("A","B30","R1","R2")):
                rows = sorted((row for row in current if row["model"]==arm),key=lambda row:row["raw_pair"])
                if not rows:
                    continue
                keys = [item["raw_pair"].replace("_","–") for item in rows]
                axs[0].plot(keys,[float(r["boundary_f1"]) for r in rows],"o-",color=COLORS[j],label=arm,ms=3)
                assd = [float(row["assd_m"]) if row["assd_m"] else np.nan for row in rows]
                axs[1].plot(keys,assd,"o-",color=COLORS[j],label=arm,ms=3)
            axs[0].set(ylabel="Contact Boundary-F1",ylim=(0,1.05))
            axs[1].set_ylabel("Contact ASSD (m)")
            for ax in axs:
                ax.set_xlabel("Unordered raw contact")
            axs[0].legend()
            self.publish(f"R06_seed{seed}_contacts",fig,axs,{"seed":seed,"contact_match":"identical raw category pair"},vector=True)

    def calibration(self):
        if not self.wants("R07"):
            return
        a = self.adapter
        seal = a.final["r2_calibration"]
        if not (a.root/"R2/public/h_div_3/SURVEY.json").exists():
            self.unavailable("R07",seal["status"])
            return
        survey,metadata,arrays = a.new_survey()
        fig,axs = fixed_layout(self.style,1,3,2.5)
        plot_survey(survey,a.parent.geometry,self.style,ax=axs[0],condition=a.parent.condition)
        axs[1].plot(arrays["solver_time_s"],arrays["source_amplitudes"],color=COLORS[0])
        axs[1].set(xlabel="Time (s)",ylabel="Source amplitude (code units)")
        frequencies, strength = arrays["frequencies_hz"],arrays["amplitude_spectrum"]
        include = frequencies<=10
        axs[2].plot(frequencies[include],strength[include]/strength.max(),color=COLORS[1])
        axs[2].set(xlabel="Frequency (Hz)",ylabel="Normalized amplitude")
        self.publish("R07_acquisition_waveform",fig,axs,{"frequency_band_hz":metadata["target_source_window_hz"],"survey":metadata},vector=True)
        cache = a.root/"R2/public/calibration_display.npz"
        if cache.exists() and seal.get("rows"):
            raw = a.load("R2/public/calibration_display.npz")
            case = seal["rows"][0]["model"]
            for shot in seal["shots"]:
                tag = f"{case}_shot{shot:02}_"
                group = [[("h/3",raw[tag+"o"]),("h/2",raw[tag+"i"]),("Corrected h/2",raw[tag+"corrected"])],
                         [("h/3 increment",raw[tag+"increment_o"]),("h/2 increment",raw[tag+"increment_i"]),
                          ("Increment error",raw[tag+"increment_o"]-raw[tag+"increment_i"])]]
                fig,axs,m = wave_plate(self.style,self.preset,survey,shot,arrays["time_s"],group)
                self.publish(f"R07_public_calibration_shot{shot:02}",fig,axs,{"model":case,**m})
        observe = a.root/"R2/OBSERVATION_SEALED.json"
        if not observe.exists():
            self.unavailable("R07","P05 timed wavefields unavailable because R2 observation was not activated")
            return
        observation_seal = a.load("R2/OBSERVATION_SEALED.json")
        if observation_seal["status"] == "COMPLETED":
            archive = a.load("R2/private/observations.npz")
            for split, observed in (("train", a.sealed(observation_seal["train"])),
                                    ("heldout", a.load("R2/private/heldout.npz"))):
                shot = int(observed["shots"][0])
                groups = [[("Clean", archive["clean"][shot]), ("Observed", observed["noisy"][0])],
                          [("Realized noise", archive["realized_noise"][shot])]]
                fig, axs, details = wave_plate(self.style, self.preset, survey, shot, arrays["time_s"], groups)
                self.publish(f"R07_observed_{split}", fig, axs, {"split": split, **details})
        snapshots = observation_seal.get("capture", {})
        if snapshots.get("status") != "COMPLETED":
            self.unavailable("R07","P05 UNAVAILABLE_NOT_SAVED")
            return
        fields = a.sealed(snapshots)
        xy = fields["spacing_depth_y_x_m"]
        planes = [(key,fields[key].squeeze()[:, fields[key].squeeze().shape[1]//2,:]) for key in fields if key.startswith("second_")]
        fig,axs = fixed_layout(self.style,2,2,2.35)
        lim = apply_limits([values for _, values in planes],symmetric=True,percentile=99.5)
        top_cover,n_side,_ = a.load("R2/public/h_div_3/GRID.json")["coarse_extensions_depth_side_bottom"]
        x_min = a.parent.geometry.axes[0][0] - n_side * xy[2] * 3
        z_top = a.parent.geometry.axes[2][-1] + top_cover * xy[0] * 3
        for ax,(key,plane) in zip(axs,planes):
            extent = np.array([x_min,x_min+xy[2]*(plane.shape[1]-1),z_top-(plane.shape[0]-1)*xy[0],z_top])/1000.
            im = ax.imshow(plane,extent=extent,origin="upper",cmap=self.style["difference_cmap"],
                           vmin=lim["vmin"],vmax=lim["vmax"],interpolation="none")
            ax.axhline(survey.source_xyz_m[0,2]/1000.,ls="--",color="#384049",lw=.8)
            ax.set(title=key.split("_")[-1]+" s",xlabel="X (km)",ylabel="Elevation (km)")
        fig.colorbar(im,ax=axs,label="Scalar wavefield (code units)",extend=lim["extend"])
        self.publish("R07_actual_wavefields",fig,axs,{"source_shot":int(fields["shot"]),"times_s":fields["times_s"].tolist(),"limits":lim})

    def physical(self):
        if not self.wants("R08"):
            return
        a = self.adapter
        if "predictions" not in a.final["r2"]:
            self.unavailable("R08",a.r2["status"])
            return
        reference_only = a.final["r2"].get("reference_only", False)
        plotted_model = "R1" if reference_only else "R2"
        if reference_only:
            self.unavailable("R08", "R2 optimized models unavailable. The displayed scores are sealed models evaluated on the new data.")
        survey,_,arrays = a.new_survey()
        files = a.final["r2"]["predictions"]
        lookup = {key: file["file"] for file in files for key in file["arrays"]}

        def item(key, index=None):
            if key in lookup:
                value = a.load("evaluation/R2_waves/"+lookup[key])[key]
                return value if index is None else value[index]
            for stored,filename in lookup.items():
                if stored.startswith(key+"__rows_"):
                    start, stop = map(int,stored.split("__rows_")[-1].split("_"))
                    if start<=index<stop:
                        return a.load("evaluation/R2_waves/"+filename)[stored][index-start]
            raise KeyError(key)

        for split, shots in (("train",survey.train_ids),("heldout",survey.heldout_ids)):
            shot = shots[0]
            obs = item(split+"_observed",0)
            for seed in self.preset["seeds"]:
                groups = []
                for key,title in (("R_o","Independent"),("R_corr","Corrected")):
                    pred = item(f"seed{seed}_{split}_{plotted_model}_{key}",0)
                    groups.append([("Observed",obs),(title,pred),("Residual",pred.astype(np.float64)-obs)])
                fig,axs,metadata = wave_plate(self.style,self.preset,survey,shot,arrays["time_s"],groups,shared_rows=True)
                self.publish(f"R08_seed{seed}_{plotted_model}_{split}",fig,axs,
                             {"split":split,"seed":seed,"model":plotted_model,**metadata})
            indices = trace_indices(survey,shot,survey.line(shot,"X"))
            if indices:
                fig,axs = fixed_layout(self.style,len(indices),1,1.66)
                for ax,rid in zip(axs,indices):
                    traces = {"Observed":obs[rid],"Independent":item(f"seed42_{split}_{plotted_model}_R_o",0)[rid],
                              "Corrected":item(f"seed42_{split}_{plotted_model}_R_corr",0)[rid]}
                    plot_trace_comparison(traces,arrays["time_s"],self.style,ax=ax)
                    ax.set_title(f"Receiver {rid}")
                axs[0].legend()
                self.publish(f"R08_seed42_{plotted_model}_{split}_traces",fig,axs,
                             {"split":split,"shot":shot,"receivers":indices,"model":plotted_model},vector=True)
        fig, axs = fixed_layout(self.style,1,2,2.45)
        for i,(seed,record) in enumerate(a.final["r2"]["physical"].items()):
            for ax,key in zip(axs,("R_corr","R_o")):
                models = ["A","B30","R1"] if reference_only else ["A","B30","R1","R2"]
                ax.plot(models,[record["heldout"][case][key] for case in models],"o-",label=f"Seed {seed}",color=COLORS[i])
                ax.set_ylabel("Held-out "+("corrected R" if key=="R_corr" else "independent R"))
                ax.margins(y=.12)
        axs[0].legend()
        self.publish("R08_heldout_comparison",fig,axs,vector=True)

    def evaluation(self):
        if not self.wants("R09"):
            return
        a = self.adapter
        end = a.final["r2"] if "geology" in a.final["r2"] else a.final["r1"]
        stage = "R2" if "geology" in a.final["r2"] else "R1"
        fig,axs = fixed_layout(self.style,2,2,1.95)
        metrics = (("miou","Common mIoU"),("truth_miou","Truth classes mean IoU"),
                   ("boundary_f1","Boundary-F1"),("absent_class_fraction","Absent-class FP fraction"))
        for i,seed in enumerate(self.preset["seeds"]):
            result = end["geology"]["effective"][str(seed)]["models"]
            order = list(result)
            for ax,(key,title) in zip(axs,metrics):
                ax.plot(order,[result[arm][key] for arm in order],".-",color=COLORS[i],label=f"Seed {seed}")
                ax.set_ylabel(title)
        axs[0].legend()
        self.publish("R09_geology_scores",fig,axs,{"last_scored_stage":stage},vector=True)
        fig,axs = fixed_layout(self.style,1,2,2.45)
        for i,seed in enumerate(self.preset["seeds"]):
            result = a.final["r1"]["physical"][str(seed)]
            for ax,split in zip(axs,("train","heldout")):
                arms = ["A","B30","R1"]
                ax.plot(arms,[result[split][arm]["r"] for arm in arms],".-",color=COLORS[i],label=f"Seed {seed}")
                ax.set_ylabel(f"{split.capitalize()} hard R")
        axs[0].legend()
        self.publish("R09_old_data_physical",fig,axs,{"observations":"original 1–5 Hz"},vector=True)
        records = list(csv.DictReader(a.load(f"evaluation/{stage}_strata.csv").splitlines()))
        for seed in self.preset["seeds"]:
            fig,axs = fixed_layout(self.style,1,3,2.45)
            for i,arm in enumerate(("A","B30","R1","R2")):
                rows = {rec["stratum"]:float(rec["accuracy"]) for rec in records if rec["model"]==arm and int(rec["seed"])==seed}
                if not rows:
                    continue
                for ax,sequence in zip(axs,(("shallow","middle","deep"),("0–4h","4–8h","8–16h",">=16h"),("edge","interior"))):
                    ax.plot(sequence,[rows.get(group,np.nan) for group in sequence],".-",color=COLORS[i],label=arm)
                    ax.set_ylabel("Accuracy")
            axs[0].legend()
            self.publish(f"R09_seed{seed}_strata",fig,axs,{"seed":seed,"last_scored_stage":stage},vector=True)


def render_batch(adapter, style, preset, output, requested=None):
    plate = Plates(adapter,style,preset,output,requested)
    with plot_context(style):
        for method in (plate.r0,plate.convergence,plate.velocity,plate.reconstruction,plate.structure,
                       plate.calibration,plate.physical,plate.evaluation):
            method()
    adapter.verify_unchanged()
    return plate.records


def vtk_pack(adapter, run):
    import pyvista as pv
    geo = adapter.parent.geometry
    target = int(adapter.parent.truth["target_raw_id"])
    directory = run/"data/vtk"
    directory.mkdir(parents=True,exist_ok=True)
    volumes = {**adapter.velocities, "True labels": adapter.models(42)["True"]}
    for seed in (42,142):
        volumes.update({f"seed{seed}_{name}":volume for name,volume in adapter.models(seed).items() if name!="True"})
    products = []
    for name, field in volumes.items():
        key = name.strip().replace(" ","_").lower()
        grid = vtk_grid(field,geo,key)
        path = directory / f"{key}.vtr"
        grid.save(path)
        inp = pv.read(path)
        nodal = field.kind=="continuous"
        values = inp.point_data[key] if nodal else inp.cell_data[key]
        np.testing.assert_array_equal(values.reshape(geo.shape,order="F"),field.values)
        for coords,expected in zip((inp.x,inp.y,inp.z),geo.axes if nodal else geo.edges):
            np.testing.assert_array_equal(coords,expected)
        products.append({"file":str(path.relative_to(run)),"sha256":file_digest(path),"nodes":inp.n_points,"cells":inp.n_cells})
        if not nodal:
            mesh = visible_surface(field,geo,(field.values==target)&adapter.parent.condition.support)
            path = directory / f"{key}_target.vtp"
            mesh.save(path)
            reread = pv.read(path)
            np.testing.assert_array_equal(mesh.faces,reread.faces)
            np.testing.assert_array_equal(mesh.points,reread.points)
            products.append({"file":str(path.relative_to(run)),"sha256":file_digest(path),"nodes":reread.n_points,"cells":reread.n_cells})
    return products


def write_documents(run,records):
    index = ["# Stage30-R 图件索引",""]
    captions = {language:["# Stage30-R 图注" if language=="zh" else "# Stage30-R Figure captions",""] for language in ("zh","en")}
    for family in CAPTIONS:
        index.extend(["## "+family,""])
        for i,language in enumerate(captions):
            captions[language].extend(["## "+family,"",CAPTIONS[family][i],""])
        for item in records.get(family,[]):
            if item["status"] != "RENDERED":
                index.append("- "+item["reason"])
            else:
                name = Path(item["path"]).name
                index.append(f"- {name} · [PNG](figures/{item['path']}.png) · [PDF](figures/{item['path']}.pdf)")
        index.append("")
    (run/"FIGURES.md").write_text("\n".join(index),encoding="utf-8")
    for language,lines in captions.items():
        (run/f"CAPTIONS_{language}.md").write_text("\n".join(lines),encoding="utf-8")


def render(run,parent,config):
    from scripts.stage30_viz.check_delivery import preview_sheet, small_image
    from tempfile import TemporaryDirectory

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("LP_NUM_THREADS","8")
    adapter = Stage30R(run,parent)
    style,preset = setup_style()
    output = run/"figures"
    records = render_batch(adapter,style,preset,output)
    geo = adapter.parent.geometry
    data = {**adapter.geology,"x_m":geo.axes[0],"y_m":geo.axes[1],"z_m":geo.axes[2],
            "well_xy":adapter.parent.condition.well_xy,"surface_z_m":adapter.parent.condition.surface_z_m,
            **{key.replace(" ","_")+"_vp_m_s":field.values for key,field in adapter.velocities.items()}}
    original = adapter.parent
    data["wavelet_original"] = original.survey_arrays["source_amplitudes"]
    data["time_wavelet_original_s"] = original.survey_arrays["solver_time_s"]
    data["record_time_s"] = original.time_s
    waveform = adapter.load("evaluation/R1_predictions.npz")
    for key,value in waveform.items():
        data["r1_"+key] = value[0] if value.ndim==3 else value
    if (run/"R0/display_gathers.npz").is_file():
        data.update({"r0_"+key:value for key,value in adapter.load("R0/display_gathers.npz").items()})
    if (run/"R2/public/h_div_3/SURVEY.json").is_file():
        _,_,arrays = adapter.new_survey()
        data.update({"r2_"+key:value for key,value in arrays.items()})
    shards = export_arrays(run/"data","stage30_r",data,max_bytes=43_000_000)
    vtk = vtk_pack(adapter,run)
    (run/"data/DATA_DICTIONARY.md").write_text(
        "# 绘图数据\n\n地质数组使用 XYZ 米制节点坐标，离散类别支撑为裁至物理域的 Voronoi 单元。"
        "炮集使用 receiver × time 顺序及真实有效道，振幅为代码单位。原始完整炮集与细网格每炮缓存的 SHA-256 见封存记录。"
        "分卷键的行范围采用半开区间，分卷数据已逐项回读。\n",encoding="utf-8")
    write_json(run/"data/DATA_EXPORTS.json",{"shards":shards,"vtk":vtk},replace=True)
    write_json(output/"STYLE_RESOLVED.json",{"style":style,"preset":preset},replace=True)
    second = run/"redraw_R04_R05"
    independent = Stage30R(run,parent)
    rerender = render_batch(independent,style,preset,second,{"R04","R05"})
    contrasts, reviews = [], []
    for group in ("R04","R05"):
        initial, again = records[group][0], rerender[group][0]
        skip = {"group_files","panels"}
        if {k:v for k,v in initial.items() if k not in skip} != {k:v for k,v in again.items() if k not in skip}:
            raise ValueError(f"Independent {group} view metadata mismatch")
        with Image.open(output/(initial["path"]+".png")) as left, Image.open(second/(again["path"]+".png")) as right:
            delta = np.abs(np.asarray(left.convert("RGB"),dtype=np.int16)-np.asarray(right.convert("RGB"),dtype=np.int16))
            contrasts.append({"family":group,"plate":initial["path"],"same_frozen_metadata":True,"mean_delta_255":float(delta.mean())})
    png_previews,pdf_previews = [], []
    with TemporaryDirectory(prefix="stage30r_plot_check_") as tmp:
        pdf_tmp = Path(tmp)/"converted"
        for plates in records.values():
            for item in plates:
                if item["status"]!="RENDERED":
                    continue
                path = output/item["path"]
                for name,digest in item["group_files"].items():
                    if file_digest(path.parent/name)!=digest:
                        raise ValueError(f"Group plot bytes changed at {name}")
                with Image.open(path.with_suffix(".png")) as img:
                    dpi=list(img.info["dpi"])
                    if min(dpi)<599.9:
                        raise ValueError(f"Plate DPI is short of frozen style: {path}")
                    png=small_image(img)
                subprocess.run(["pdftoppm","-singlefile","-scale-to","880","-png",str(path.with_suffix(".pdf")),str(pdf_tmp)],
                               capture_output=True,check=True)
                with Image.open(pdf_tmp.with_suffix(".png")) as img:
                    pdf=small_image(img)
                if min(np.asarray(png).std(),np.asarray(pdf).std())<2.:
                    raise ValueError(f"Empty appearance at {path}")
                png_previews.append((path.name,png))
                pdf_previews.append((path.name,pdf))
                reviews.append({"plate":item["path"],"png_decoded":True,"pdf_rendered":True,"dpi":dpi})
    loc = output/"inspection"
    loc.mkdir(exist_ok=True)
    for kind,series in (("png",png_previews),("pdf",pdf_previews)):
        for i in range(0,len(series),6):
            preview_sheet(series[i:i+6],loc/f"{kind}_{i//6+1:02d}.png",i)
    write_documents(run,records)
    write_json(output/"FIGURE_REVIEW_RECEIPT.json",{"opened":reviews,"redraw":contrasts},replace=True)
    head = read_json(run/"PROTOCOL.json")["git_head"]
    write_json(output/"FIGURE_MANIFEST.json",{"status":"COMPLETED","figures":records,"source_head":head,
               "array_assets":adapter.assets,"original_assets":original.inventory()["files"],"style":style["id"]},replace=True)


def render_reference(run, parent, config):
    """Append the recovered R08 figures while leaving the earlier report intact."""
    adapter = Stage30R(run, parent)
    reference = adapter.load("evaluation/R2_REFERENCE.json")
    output = run / "figures_reference"
    output.mkdir(parents=True, exist_ok=True)
    if reference["status"] != "COMPLETED":
        write_json(output / "VERIFICATION.json", {"status": reference["status"], "reason": reference["reason"]})
        return
    for record in reference["predictions"]:
        path = run / "evaluation/R2_waves" / record["file"]
        if file_digest(path) != record["sha256"]:
            raise ValueError(f"R2 reference waveform shard changed: {path}")
    adapter.final["r2"].update(reference)
    style, preset = setup_style()
    with plot_context(style):
        plates = Plates(adapter, style, preset, output, {"R08"})
        plates.physical()
    adapter.verify_unchanged()
    checked = []
    index = ["# R08 独立正演评价", "", "原 A、B30、R1 及可用连续 FWI 使用新观测作独立评价。"
             "图中 R1 是原观测续跑候选，R2 源优化未启动。", ""]
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix="stage30r_ref_pdf_") as folder:
        scratch = Path(folder) / "pdf"
        for row in plates.records["R08"]:
            if row["status"] != "RENDERED":
                index.extend([row["reason"], ""])
                continue
            path = output / row["path"]
            with Image.open(path.with_suffix(".png")) as img:
                if min(img.info["dpi"]) < 599.9 or np.asarray(img.convert("L")).std() < 2.:
                    raise ValueError(f"Bad reference PNG: {path}")
            subprocess.run(["pdftoppm", "-singlefile", "-scale-to", "1000", "-png",
                            str(path.with_suffix(".pdf")), str(scratch)], check=True, capture_output=True)
            with Image.open(scratch.with_suffix(".png")) as image:
                if np.asarray(image.convert("L")).std() < 2.:
                    raise ValueError(f"Empty reference PDF: {path}")
            checked.append(row["path"])
            index.append(f"- {path.name} · [PNG]({row['path']}.png) · [PDF]({row['path']}.pdf)")
    write_json(output / "FIGURE_MANIFEST.json", {"figures": plates.records, "array_assets": adapter.assets, "style": style["id"]},
               replace=True)
    (output / "FIGURES.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    lines = ["# Stage30-R 独立正演补充报告", "",
             "R2 公开校准和新观测均完成。第一个全尺寸 h/2 伴随超过单卡显存，源优化状态为 PARTIAL_RESOURCE_LIMIT。"
             "在同一运行中恢复了封存模型的两种独立物理评价，复用了公开校准缓存。", "",
             "| Seed | 模型 | 训练 R_o | 留出 R_o | 训练 R_corr | 留出 R_corr |",
             "|---|---|---:|---:|---:|---:|"]
    for seed,scores in reference["physical"].items():
        train,held = scores["train"],scores["heldout"]
        for label in train:
            row = [train[label]["R_o"],held[label]["R_o"],train[label]["R_corr"],held[label]["R_corr"]]
            lines.append("| " + " | ".join([str(seed),label,*(f"{r:.6g}" if r is not None else "NA" for r in row)]) + " |")
    lines.extend(["", "主物理证据使用 h/3 独立算子的 R_o。R_corr 使用公开背景校正的 h/2 算子。", ""])
    for split,row in reference["truth_mismatch"].items():
        data = row["H"]
        lines.append(f"- {split} H 带真值相对失配 {data['R_mismatch_truth']:.6g}，失配与实际噪声之比 "
                     f"{data['mismatch_vs_noise']:.6g}，有效 SNR {data['snr_db']:.8f} dB。")
    lines.extend(["", "- [图件](../figures_reference/FIGURES.md) · [完整独立评价](../evaluation/R2_REFERENCE.json)",
                  "- [分炮、频带与偏移距结果](../evaluation/R2_physical.csv)", ""])
    supplement = run / "reports" / "R2_REFERENCE.md"
    supplement.parent.mkdir(exist_ok=True)
    supplement.write_text("\n".join(lines), encoding="utf-8")
    report = run / "REPORT.md"
    if report.is_file():
        original = report.read_text(encoding="utf-8")
        previous = "本轮仅有已实现的公开校准结果。独立 h/3 新观测评价及 R2 优化结果按可用状态记录。"
        updated = "已在新观测上完成封存模型的独立 h/3 和背景校正 h/2 评价。R2 源优化保持资源受限状态。\n\n" \
                  "- [独立评价补充报告](reports/R2_REFERENCE.md) · [R08 图件](figures_reference/FIGURES.md)"
        original = original.replace(previous, updated)
        failure = adapter.r2.get("reason", "")
        if failure and "GPU memory" in failure:
            original = original.replace(failure, "首个全尺寸 h/2 分段伴随超过单卡显存。求解器原始错误记录在 R2_SEALED.json。")
        report.write_text(original, encoding="utf-8")
    overview = run / "FIGURES.md"
    if overview.is_file():
        original = overview.read_text(encoding="utf-8")
        unavailable = "## R08\n\n- PARTIAL_RESOURCE_LIMIT"
        updated = "## R08\n\n- [恢复后的独立正演图件](figures_reference/FIGURES.md)\n- R2 源优化资源受限。"
        overview.write_text(original.replace(unavailable, updated), encoding="utf-8")
    write_json(output / "VERIFICATION.json", {"status": "COMPLETED", "rendered": checked,
               "locked_input_arrays": adapter.assets, "original_optimization_status": reference["optimization_status"]})
