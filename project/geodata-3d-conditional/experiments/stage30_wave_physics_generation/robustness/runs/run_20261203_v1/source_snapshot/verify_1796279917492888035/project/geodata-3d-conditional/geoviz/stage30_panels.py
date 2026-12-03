"""The Stage30-V figure preset, composed from array-only plotting primitives."""

from dataclasses import dataclass, replace

from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from .comparison import paired_changes, target_errors, target_geometry
from .contracts import DisplaySpec, FigureSpec, VolumeData
from .coordinates import section_data
from .geology import class_legend, plot_section, render_geology, render_geology_comparison, render_target_bodies
from .inversion import plot_velocity_comparison, plot_velocity_profiles
from .seismic import display_values, plot_shot_gather, plot_survey, plot_trace_comparison, trace_indices
from .styles import apply_limits


@dataclass
class Plate:
    suffix: str
    figure: object
    axes: list
    metadata: dict
    diagnostic: bool = False
    vector: bool = False


CATALOG = {i: FigureSpec(i, family, title, zh, en, optional=i == "P05") for i, family, title, zh, en in (
    ("P01", "seismic", "Acquisition and Vp", "真值 Vp、采集位置与沿剖面的扩展域。PML 边界表示数值计算范围。", "True Vp, acquisition geometry and computational boundaries. The idealized acoustic cover and PML are model components."),
    ("P02", "seismic", "Source wavelet", "实际注入波子和归一化振幅谱采用求解器时轴，阴影标示声明频带。", "Injected source on the solver time axis and its normalized amplitude spectrum. Shading marks the declared band."),
    ("P03", "seismic", "Common-shot gathers", "使用封存顺序中的第一训练炮与第一留出炮，选择距炮点最近的正交接收线。灰色缺道及叉号表示排除的近偏移道。原始炮集、噪声各有共同色标。", "First sealed training and held-out shots along the nearest orthogonal receiver lines. Grey columns and crosses mark excluded traces. Recorded gathers and injected noise have separate shared scales."),
    ("P04", "seismic", "Background-difference response", "观察与计算记录均减对应炮道的同一背景预测，使用固定对称灰度。差分包含多种传播成分。", "Observed and calculated gathers subtract the same record from the public background, with fixed symmetric display limits. The difference contains multiple propagation components."),
    ("P05", "seismic", "Wavefield snapshots", "历史资产仅保存末时刻波场，传播快照序列未保存。", "The archived terminal wavefield provides no saved propagation snapshot sequence."),
    ("P06", "inversion", "True / Initial / FWI Vp", "原始固定剖面的真值、公开背景、封存入选 FWI 速度，地下完整有限范围共用色标。", "True, initial and sealed selected FWI velocities on fixed physical sections, using the full underground data range."),
    ("P07", "inversion", "Vp errors", "背景减真值与 FWI 减真值在原地下域 U 上比较，全部固定剖面共用零对称色标。", "Initial minus true and FWI minus true on the original underground unknown domain, using a common zero-centered scale."),
    ("P08", "inversion", "Vertical Vp profiles", "公开几何预设的井外柱。真值用离散阶梯，其他模型以原样本连线。位置图使用实际世界坐标。", "Fixed off-well profiles. True Vp is shown as a step curve and the other models connect original samples."),
    ("P09", "inversion", "Observed / Calculated / Residual", "同炮同线的标准三列对照。残差为计算减观测。背景差分版本对观测和计算执行相同变换，残差保持原定义。", "Observation, prediction and prediction-minus-observation residual on the same line. The background-difference version applies identical subtraction to observation and prediction."),
    ("P10", "inversion", "Fixed trace comparison", "按有效道绝对偏移距的固定分位点取样。波形采用原时轴和振幅。频带收敛历史独立显示。", "Fixed valid receiver quantiles of absolute offset. Traces retain original timing and amplitude. Frequency-stage convergence is shown separately."),
    ("P11", "geology", "Geology and sparse conditions", "真值完整体、公开条件及带原井的真值切角。条件体只显示 M0 内已观测地下岩性。", "True complete volume, observed geological support, and true cutaway with original wells. The condition view displays observed underground cells in M0."),
    ("P12", "geology", "Geological reconstruction", "两个源分别展示真值、Flow-only 与制导有效硬场。上下排共用正交相机与包围盒，下排为固定 L 形显示切角。", "True, Flow-only and guided effective hard labels shown separately for both seeds. Full volumes and fixed L-shaped cutaways share one orthographic camera and domain footprint."),
    ("P13", "geology", "Target lithology", "目标 raw 类别由资产读取。保留全部目标碎片，线框与原井作为空间参考。", "The archived target class is isolated with all components retained. The domain outline and observed wells provide spatial references."),
    ("P14", "geology", "Sections and target geometry", "固定正交剖面与封存界面点。厚度为各柱目标体素物理支撑长度之和。高程差仅在双方单段有效柱上显示。", "Fixed sections and sealed interface points. Column thickness sums the physical support of target voxels. Elevation differences use common single-interval columns."),
    ("P15", "geology", "Changes and target errors", "只在 U 内绘制纠正、新错误、持续正确和持续错误，以及目标类别的 TP、FP、FN。", "Paired corrections, new errors, persistent correctness and persistent errors are displayed in U, with target true positives, false positives and false negatives."),
    ("P16", "comparison", "Two-source comparison", "分别读取两源封存指标和硬岩性预测。三维重建详见同相机的两份 P12。", "Sealed metrics and hard-label predictions are retained per seed. Both matching 3D reconstructions are shown under P12."),
    ("D01", "diagnostic", "FWI diagnostics", "按频带分开显示批损失与完整检查点指标。梯度为保存的一次 Vp 目标导数。", "Batch objectives are separated by frequency band. Checkpoint metrics and the saved Vp gradient are shown as separate diagnostics."),
    ("D02", "diagnostic", "Guidance diagnostics", "数值来自各源的封存更新和完整炮组候选评分，竖线为频带或硬前向阶段切换。", "Sealed update diagnostics and full training candidate scores per seed. Lines identify optimization stage transitions."),
    ("D03", "diagnostic", "Fine-grid shot", "同炮同接收线的粗细网格记录与实际噪声。背景归一差异是离散敏感诊断。", "Coarse and refined recordings, using the same shot and receiver line, paired with realized noise. The background-normalized difference is a discretization diagnostic."),
    ("D04", "diagnostic", "Raw decoding and codebook", "对比原始和有效映射，并展示 Stage30 保存的速度码本。", "Original and effective decoding, with the saved Stage30 velocity codebook."),
)}


def setup(style, rows=1, cols=1, *, height=2.5, width=None):
    fig, axs = plt.subplots(rows, cols, squeeze=False, layout="constrained",
                             figsize=((width or style["double_width_mm"]) / 25.4, height))
    return fig, axs


def data_style(style, scale, cmap):
    return {"vmin": scale["vmin"], "vmax": scale["vmax"], "cmap": cmap}


def bins(ax, x, y, data, style_args):
    img = ax.pcolormesh(x, y, np.ma.masked_invalid(data.T), shading="flat", rasterized=True, **style_args)
    ax.set(xlabel="X (km)", ylabel="Y (km)", aspect="equal")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    return img


class Stage30Panels:
    def __init__(self, data, style, preset, seeds):
        self.d, self.s, self.p, self.seeds = data, style, preset, seeds
        self.g, self.c = data.geometry, data.condition
        self.idx = data.section_indices
        self.views = preset["view"]

    def receiver_lines(self):
        s = self.d.survey
        for split, shot in (("train", s.train_ids[0]), ("heldout", s.heldout_ids[0])):
            yield split, shot, {axis: s.line(shot, axis) for axis in "XY"}

    def profile_locations(self):
        wells = set(map(tuple, self.c.well_xy))
        return [tuple(p) for p in self.p["profile_xy"] if tuple(p) not in wells and self.c.support[p[0], p[1]].any()]

    def acquisition(self):
        d, s, g = self.d, self.s, self.g
        fig, axes = setup(s, cols=2, height=3.0)
        xz, xy = axes[0]
        image = plot_section(VolumeData(d.truth["vp"]/1000,"continuous","km/s"), g, "Y", self.idx["Y"], s,
                             ax=xz, cmap=s["continuous_cmap"])
        xz.plot(g.axes[0]/1000, self.c.surface_z_m[:, self.idx["Y"]]/1000, color="white", ls="--", label="Public surface")
        xz.axhline(d.sampling["plane_z_m"]/1000, color="#ba6c31", label="Acquisition plane")
        xz.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=2, fontsize=7,
                  handles=[Line2D([], [], color="#596675", ls="--", label="Public surface"),
                           Line2D([], [], color="#ba6c31", label="Acquisition plane")])
        plot_survey(d.survey, g, s, ax=xy, condition=self.c)
        fig.colorbar(image, ax=xz, label="Vp (km/s)", shrink=.73)
        yield Plate("acquisition", fig, list(axes[0]), {"fixed_Y": self.idx["Y"], "Vp_km_s": list(image.get_clim()), "unit": "km"})

        fig, axes = setup(s, height=2.5, width=s["single_width_mm"])
        ax = axes[0, 0]
        x, y, z = g.axes
        setting = d.sampling
        h = (x[1]-x[0])/1000
        edges = setting["edge_padding"] * h
        pml = setting["pml_width_cells"] * h
        x0, x1 = x[[0, -1]] / 1000
        z0, z1 = z[[0, -1]] / 1000
        domain = (x0 - edges, z0 - setting["bottom_padding"] * h, x1 + edges, z1 + setting["top_cover"] * h)
        for b, label, color, ls in (([x0,z0,x1,z1], "Original grid", "#455364", "-"),
                                    (domain, "Extension", "#55828b", "--"),
                                    ([domain[0]-pml,domain[1]-pml,domain[2]+pml,domain[3]+pml], "Outer PML", "#995d62", ":")):
            ax.add_patch(Rectangle((b[0],b[1]), b[2]-b[0], b[3]-b[1], fill=False, ec=color, ls=ls, label=label))
        surface = self.c.surface_z_m[:, self.idx["Y"]]/1000
        ax.fill_between(x/1000, surface, z1, color="#cfe1ed", alpha=.65, label="Acoustic cover")
        ax.axhline(setting["plane_z_m"]/1000, color="#ba6c31", label="Acquisition plane")
        ax.autoscale_view()
        ax.set(xlabel="X (km)", ylabel="Elevation (km)", aspect="equal")
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.22), ncol=2, fontsize=7)
        yield Plate("boundaries", fig, [ax], {"extension_m": [float(v*1000) for v in domain], "pml_width_m": pml*1000}, vector=True)

    def wavelet(self):
        a = self.d.survey_arrays
        fig, axes = setup(self.s, cols=2, height=2.35)
        ax, spectrum = axes[0]
        ax.plot(a["solver_time_s"], a["source_amplitudes"], color="#242b35")
        ax.set(xlabel="Time (s)", ylabel="Source amplitude (code units)")
        wavelength = a["amplitude_spectrum"] / a["amplitude_spectrum"].max()
        spectrum.axvspan(1, 5, color="#d9e7e8", alpha=.58)
        spectrum.plot(a["frequencies_hz"], wavelength, color="#242b35")
        spectrum.axvline(self.d.sampling["significant_frequency_hz"], ls=":", color="#995d62")
        spectrum.set(xlim=(0, 8), xlabel="Frequency (Hz)", ylabel="Normalized amplitude", ylim=(0, 1.07))
        yield Plate("injected", fig, list(axes[0]), {"solver_dt_s": self.d.sampling["solver_dt_s"], "time_axis": "solver",
                    "band_hz": [1, 5], "significant_frequency_hz": self.d.sampling["significant_frequency_hz"]}, vector=True)

    def _records(self, seed, split, shot, method_names):
        return {name: self.d.record(seed, split, source, shot) for name, source in method_names.items()}

    def _shared_gather_limits(self, variants):
        values = []
        for shot, lines, fields in variants:
            for axis, indices in lines.items():
                for array in fields:
                    gather = self.d.gather(array, shot, axis, indices)
                    values.append(gather.amplitudes[gather.valid])
        return apply_limits(values, symmetric=True, percentile=self.p["gather_percentile"])

    def _gather_plate(self, suffix, split, shot, lines, fields, groups, *, seed=None, transforms="identity", scales=None):
        g = {(axis, name): self.d.gather(a, shot, axis, indices) for axis, indices in lines.items() for name, a in fields.items()}
        display = DisplaySpec(clip_percentile=self.p["gather_percentile"])
        if scales is None:
            limits = [apply_limits((display_values(g[axis, name], display)[0] for axis in lines for name in group),
                                   symmetric=True, percentile=display.clip_percentile) for group in groups]
        else:
            limits = scales
        fig, axes = setup(self.s, len(lines), len(fields), height=2.34*len(lines))
        columns = dict(zip(fields, range(len(fields))))
        for row, axis in enumerate(lines):
            for group, scale in zip(groups, limits):
                display_set = replace(display, limits=(scale["vmin"], scale["vmax"]))
                for name in group:
                    ax = axes[row, columns[name]]
                    image = plot_shot_gather(g[axis, name], self.s, display=display_set, ax=ax, annotate_excluded=True)
                    if row == 0:
                        ax.set_title(name)
                if row == len(lines) - 1:
                    fig.colorbar(image, ax=[axes[r, columns[name]] for r in range(len(lines)) for name in group],
                                 extend=scale["extend"], pad=.02, shrink=.80, label="Amplitude (code units)")
        choices = {axis: {"receiver_ids": g[axis, next(iter(fields))].receiver_ids.tolist(),
                          "excluded": g[axis, next(iter(fields))].receiver_ids[~g[axis, next(iter(fields))].valid].tolist(),
                          "position_m": g[axis, next(iter(fields))].receiver_coordinate_m.tolist()} for axis in lines}
        return Plate(suffix + "_" + split, fig, list(axes.ravel()), {"seed": seed, "shot_id": shot, "split": split,
                     "receiver_lines": choices, "time_s": [0.0, float(self.d.time_s[-1])], "dt_s": self.d.sampling["record_dt_s"],
                     "field_order": list(fields), "display_transform": transforms, "gain": "none", "scales": limits})

    def gathers(self):
        seed = self.seeds[0]
        lines_for_shots = list(self.receiver_lines())
        shared = self._shared_gather_limits((shot, lines, self._records(seed, split, shot, {"Clean": "Clean", "Observed": "Observed"}).values())
                                            for split, shot, lines in lines_for_shots)
        noise = self._shared_gather_limits((shot, lines, [self.d.record(seed, split, "Noise", shot)]) for split, shot, lines in lines_for_shots)
        for split, shot, lines in lines_for_shots:
            fields = self._records(seed, split, shot, {name:name for name in ("Clean", "Observed")})
            yield self._gather_plate("recorded", split, shot, lines, fields, [list(fields)], scales=[shared])
            yield self._gather_plate("noise", split, shot, lines, self._records(seed, split, shot, {"Noise":"Noise"}), [["Noise"]], scales=[noise])

    def enhancements(self):
        scenes = []
        for split, shot, lines in self.receiver_lines():
            seed = self.seeds[0]
            background = self.d.record(seed, split, "Initial", shot)
            observed = self.d.record(seed, split, "Observed", shot) - background
            fwi = self.d.record(seed, split, "FWI", shot) - background
            for seed in self.seeds:
                fields = {"Observed": observed, "FWI": fwi, **{name:self.d.record(seed, split, name, shot)-background for name in ("Flow-only", "Guided")}}
                scenes.append((seed, split, shot, lines, fields))
        shared = self._shared_gather_limits((shot, lines, fields.values()) for _, _, shot, lines, fields in scenes)
        for seed, split, shot, lines, fields in scenes:
            yield self._gather_plate(f"seed{seed}", split, shot, lines, fields, [list(fields)], seed=seed, scales=[shared],
                                     transforms="each amplitude minus the single sealed public background prediction for the same shot, receiver and sample")

    def velocities(self):
        for axis in "YXZ":
            fig, panels, lim = plot_velocity_comparison(self.d.velocities(), self.g, [(axis,self.idx[axis])], self.s, support=self.c.support)
            yield Plate(axis, fig, panels, {"axis": axis, "section_index": self.idx[axis], "limits_km_s": lim, "support":"S",
                                           "display_axis_limits_km": [list(panels[0].get_xlim()), list(panels[0].get_ylim())]})

    def velocity_errors(self):
        models = self.d.velocities()
        fields = {f"{name} − True": VolumeData(models[name].values - models["True"].values, "continuous", "m/s") for name in ("Initial","FWI")}
        for axis in "YXZ":
            fig, panels, lim = plot_velocity_comparison(fields, self.g, [(axis,self.idx[axis])], self.s, support=self.c.unknown, difference=True)
            yield Plate(axis, fig, panels, {"axis":axis,"section_index":self.idx[axis], "limits_km_s":lim,"support":"U",
                                           "display_axis_limits_km":[list(panels[0].get_xlim()), list(panels[0].get_ylim())]})

    def profiles(self):
        positions = self.profile_locations()
        fig, panels, scale = plot_velocity_profiles(self.d.velocities(), self.g, positions, self.s, support=self.c.support)
        yield Plate("profiles", fig, panels, {"locations_xy_index": positions,"Vp_km_s": scale, "support": "S"}, vector=True)
        fig, axes = setup(self.s, height=2.7,width=self.s["single_width_mm"])
        ax = axes[0,0]
        for i, (x,y) in enumerate(positions, start=1):
            xm, ym = self.g.axes[0][x]/1000, self.g.axes[1][y]/1000
            ax.scatter(xm,ym,color="#3a719b")
            ax.annotate(str(i), (xm,ym),xytext=(4,4),textcoords="offset points")
        well = self.c.well_xy
        ax.scatter(self.g.axes[0][well[:,0]]/1000,self.g.axes[1][well[:,1]]/1000,color=self.s["well_color"], marker="+", label="Observed wells")
        ax.set(aspect="equal", xlabel="X (km)", ylabel="Y (km)", xlim=self.g.edges[0][[0,-1]]/1000, ylim=self.g.edges[1][[0,-1]]/1000)
        ax.legend(loc="lower right")
        yield Plate("locations",fig,[ax],{"locations_xy_index": positions},vector=True)

    def _ocr(self, seed, split, shot, lines, method, *, contrast=False, scales=None):
        raw = self._records(seed, split, shot, {"Observed":"Observed", "Calculated":method, "Initial":"Initial"})
        diff = raw["Calculated"] - raw["Observed"]
        corrected = {name: raw[name] - raw["Initial"] if contrast else raw[name] for name in ("Observed","Calculated")}
        mode = "background difference" if contrast else "raw"
        return self._gather_plate(f"seed{seed}_{method.lower()}_{mode.replace(' ', '_')}", split, shot, lines,
                                  {**corrected, "Residual":diff}, [["Observed","Calculated"],["Residual"]], seed=seed,
                                  transforms=f"{mode}; displayed residual always uses saved calculated amplitude minus observed amplitude", scales=scales)

    def fwi_gathers(self):
        seed = self.seeds[0]
        shots = list(self.receiver_lines())
        raw, residuals, contrast = [], [], []
        for split, shot, lines in shots:
            f = self._records(seed, split, shot, {name: name for name in ("Observed", "Initial", "FWI")})
            raw.append((shot, lines, f.values()))
            residuals.append((shot, lines, [f[k] - f["Observed"] for k in ("Initial", "FWI")]))
            contrast.append((shot, lines, [f[k] - f["Initial"] for k in ("Observed", "FWI")]))
        raw_scale, res_scale, bg_scale = (self._shared_gather_limits(values) for values in (raw, residuals, contrast))
        for split, shot, lines in shots:
            for method in ("Initial", "FWI"):
                yield self._ocr(seed,split,shot,lines,method, scales=[raw_scale,res_scale])
            yield self._ocr(seed,split,shot,lines,"FWI",contrast=True, scales=[bg_scale,res_scale])

    def traces(self):
        for split, shot, lines in self.receiver_lines():
            records = self._records(self.seeds[0], split, shot, {name:name for name in ("Observed","Initial","FWI")})
            for axis, line in lines.items():
                indices = trace_indices(self.d.survey, shot, line, self.p["trace_quantiles"])
                fig, axes = setup(self.s,len(indices),1,height=1.45*len(indices))
                source = self.d.survey.source_xyz_m[self.d.survey.shot_index(shot)]
                for row, index in enumerate(indices):
                    ax = axes[row,0]
                    plot_trace_comparison({name:array[index] for name,array in records.items()}, self.d.time_s, self.s, ax=ax)
                    offset = np.linalg.norm(self.d.survey.receiver_xyz_m[index,:2]-source[:2])/1000
                    ax.set_title(f"Receiver {index}  |  Offset {offset:.2f} km",loc="left")
                axes[0,0].legend(ncol=3,loc="upper right")
                yield Plate(split+"_"+axis,fig,list(axes[:,0]),{"shot_id":shot,"receiver_ids":indices,"axis":axis,"offset_quantiles":self.p["trace_quantiles"], "sample_ties":"ascending receiver ID", "gain":"none"},vector=True)

    def sparse(self):
        vol = self.d.volumes(self.seeds[0])["True"]
        fig, axes = plt.subplots(1,3,figsize=(self.s["double_width_mm"]/25.4,2.6))
        fig.subplots_adjust(left=.02,right=.98,bottom=.13,top=.92,wspace=.04)
        camera=[]
        for ax, title, name in zip(axes,("True","Observed conditions","Cutaway and wells"),("truth","sparse","cut")):
            _, pose = render_geology(vol,self.g,self.s,self.views,condition=self.c,ax=ax,known_only=name=="sparse",cut=name=="cut",wells=name!="truth",outline=name=="sparse",directions=name=="truth")
            ax.set_title(title)
            camera.append(pose)
        class_legend(fig,self.s,[vol],wells=True)
        yield Plate("conditions",fig,list(axes),{"camera":camera,"well_indices_xy":self.c.well_xy.tolist(),"masked_known_scene":"M0 & S"})

    def reconstructions(self):
        for seed in self.seeds:
            fig, axes, pose = render_geology_comparison(self.d.volumes(seed),self.g,self.s,self.views)
            yield Plate(f"seed{seed}",fig,axes,{"seed":seed,"camera":pose,"labels":"effective","regions":["full","cutaway"]})

    def targets(self):
        label = int(self.d.truth["target_raw_id"])
        for seed in self.seeds:
            fig,axes,poses=render_target_bodies(self.d.volumes(seed),self.g,label,self.s,self.views,condition=self.c)
            yield Plate(f"seed{seed}",fig,axes,{"seed":seed,"camera":poses,"label":label,"display":"all components"})

    def sections(self):
        label = int(self.d.truth["target_raw_id"])
        grid_edges = [e / 1000 for e in self.g.edges[:2]]
        for seed in self.seeds:
            volumes=self.d.volumes(seed)
            marks=self.d.interfaces(seed)
            fig, axes=setup(self.s,3,3,height=6.9)
            fig.get_layout_engine().set(rect=(0,.065,1,.93))
            mk=("truth","flow_only","physics_guided")
            for row, axis in enumerate("YXZ"):
                coords = [i for i in range(3) if "XYZ"[i] != axis]
                for col,(name, volume) in enumerate(volumes.items()):
                    ax=axes[row,col]
                    plot_section(volume,self.g,axis,self.idx[axis],self.s,ax=ax)
                    pts=VolumeData(marks[mk[col]+"_interface_mask"],"mask")
                    j,k=np.nonzero(section_data(pts,self.g,axis,self.idx[axis])[0])
                    ax.scatter(self.g.axes[coords[0]][k]/1000,self.g.axes[coords[1]][j]/1000,s=.28,color="#161b22",alpha=.5,rasterized=True)
                    if row==0:
                        ax.set_title(name)
            class_legend(fig,self.s,volumes.values())
            yield Plate(f"seed{seed}_sections",fig,list(axes.ravel()),{"seed":seed,"sections":self.idx,"boundary":"sealed U endpoints","category_palette":"Stage1 LABEL_COLORS"})
            target = {name:target_geometry(volume.values,self.g,label,support=self.c.support) for name,volume in volumes.items()}
            for key,title in (("total_thickness_m","Thickness (m)"),("upper_outer_m","Upper outer elevation (m)"),("lower_outer_m","Lower outer elevation (m)")):
                fields={name:np.where(d["single_interval"],d[key],np.nan) if key!="total_thickness_m" else d[key] for name,d in target.items()}
                limits=apply_limits(fields.values())
                diff = {name:fields[name]-fields["True"] for name in ("Flow-only","Guided")}
                lim_delta=apply_limits(diff.values(),symmetric=True)
                fig,axes=setup(self.s,2,3,height=4.6)
                for ax,(name,a) in zip(axes[0],fields.items()):
                    im=bins(ax,*grid_edges,a,data_style(self.s,limits,self.s["continuous_cmap"]))
                    ax.set_title(name)
                fig.colorbar(im,ax=list(axes[0]),label=title,shrink=.78)
                axes[1,0].set_visible(False)
                for ax,(name,a) in zip(axes[1,1:],diff.items()):
                    im=bins(ax,*grid_edges,a,data_style(self.s,lim_delta,self.s["difference_cmap"]))
                    ax.set_title(name+" − True")
                fig.colorbar(im,ax=list(axes[1,1:]),label="Difference (m)",shrink=.78)
                yield Plate(f"seed{seed}_{key}",fig,[*axes[0],*axes[1,1:]],{"seed":seed,"target":label,"field":key,
                            "limits": limits,"delta_limits":lim_delta,"missing":"blank; surfaces limit comparison to single-interval columns"})

    def errors(self):
        label=int(self.d.truth["target_raw_id"])
        state_colors=["#e7eeea","#168677","#c55640","#644c70"]
        target_colors=["#f2f2f2","#2c836a","#ca553d","#487aa4"]
        for seed in self.seeds:
            t,a,b=(v.values for v in self.d.volumes(seed).values())
            u=self.c.unknown
            fields={"Paired changes":paired_changes(t,a,b,u),"Flow-only target":target_errors(t,a,u,label),"Guided target":target_errors(t,b,u,label)}
            fig, axes=setup(self.s,2,3,height=4.6)
            fig.get_layout_engine().set(rect=(0,.125,1,.875))
            for row,axis in enumerate("YX"):
                for col,(name, a) in enumerate(fields.items()):
                    ax=axes[row,col]
                    values=np.where(a>=0,a,np.nan)
                    plot_section(VolumeData(values,"continuous"), self.g,axis,self.idx[axis],self.s,ax=ax,
                                 cmap=ListedColormap(state_colors if col==0 else target_colors),vmin=-.5,vmax=3.5)
                    if row==0:
                        ax.set_title(name)
            for row, (names, colors) in enumerate((("Both correct|Corrected|New error|Still wrong",state_colors),
                                                    ("Other U|Target TP|Target FP|Target FN",target_colors))):
                fig.legend(handles=[Patch(color=color,label=text) for text,color in zip(names.split("|"),colors)], loc="lower center",ncol=4,
                           bbox_to_anchor=(.5,-.004+row*.043))
            yield Plate(f"seed{seed}",fig,list(axes.ravel()),{"seed":seed,"sections":{a:self.idx[a] for a in "YX"},"support":"U", "target":label})

    def comparison(self):
        fig, axes=setup(self.s,cols=2,height=2.7)
        geo, physics=axes[0]
        labels=[]
        legend = []
        for i,seed in enumerate(self.seeds):
            e=self.d.evaluation(seed)["geology"]["effective"]
            for offset, method in ((-.16,"A"),(.16,"B")):
                name="Flow-only" if method=="A" else "Guided"
                color= self.s["methods"][name][0]
                x=np.arange(3)+(4*i)
                geo.bar(x+offset,[e[method][key] for key in ("miou","target_iou","boundary_f1")],width=.3,color=color)
                physics.bar(i+offset,e[method]["heldout"]["r"],width=.30,color=color)
                if i==0:
                    legend.append(Patch(color=color,label=name))
            labels.extend(["mIoU", "Target\nIoU", "Boundary\nF1"])
        geo.set(xticks=[4*i+j for i in range(len(self.seeds)) for j in range(3)],xticklabels=labels,ylim=(0,1),ylabel="Score")
        for i,seed in enumerate(self.seeds):
            geo.text(4*i+1,.96,f"Seed {seed}",ha="center")
        physics.set(xticks=range(len(self.seeds)),xticklabels=[f"Seed {seed}" for seed in self.seeds],ylabel="Held-out hard error R")
        physics.legend(handles=legend,loc="upper right")
        yield Plate("sealed_metrics",fig,[geo,physics],{"seeds":self.seeds,"metrics":["miou","target_iou","boundary_f1","heldout R"]},vector=True)
        variants = []
        for split, shot, lines in self.receiver_lines():
            for seed in self.seeds:
                for method in ("Flow-only","Guided"):
                    variants.append((seed,split,shot,{"X":lines["X"]},method))
        raw, residuals = [], []
        for seed, split, shot, lines, method in variants:
            f = self._records(seed, split, shot, {"Observed":"Observed", "Calculated":method})
            raw.append((shot, lines, f.values()))
            residuals.append((shot, lines, [f["Calculated"]-f["Observed"]]))
        shared = [self._shared_gather_limits(values) for values in (raw,residuals)]
        for seed, split, shot, lines, method in variants:
            yield self._ocr(seed, split, shot, lines, method, scales=shared)

    def fwi_development(self):
        trace = self.d.inversion()["trace"]
        fig, axes = setup(self.s, 2, 2, height=4.3)
        for ax, band, label in zip(axes[0], "LF", ("Low band", "Full band")):
            data = [row for row in trace if row["band"] == band]
            ax.plot([row["step"] for row in data], [row["batch_data"] for row in data], "o-", ms=3, color="#3a719b")
            ax.set(title=label, xlabel="Committed update", ylabel="Batch data objective")
        scores = self.d.fwi_diagnostics()["candidates"]
        ax = axes[1, 0]
        for band, color in (("low", "#3a719b"), ("full", "#b75d28")):
            ax.plot(["Initial", "Low end", "Full end"], [row[f"train_D_{band}"] for row in scores], "o-", color=color,
                    label=band.capitalize()+" band")
        ax.set(ylabel="Complete training data term")
        ax.legend()
        ax = axes[1, 1]
        field = np.where(self.c.support,self.d.gradient(),np.nan)
        scale = apply_limits([field],symmetric=True)
        image = plot_section(VolumeData(field,"continuous"),self.g,"Y",self.idx["Y"],self.s,ax=ax,
                             **data_style(self.s,scale,self.s["difference_cmap"]))
        ax.set_title("First Vp gradient")
        fig.colorbar(image,ax=ax,label="Derivative per m/s",shrink=.75)
        yield Plate("fwi",fig,list(axes.ravel()),{"fwi_choice":self.d.inversion()["chosen"],"gradient_scale":scale},diagnostic=True)
        fig, axes, limits = plot_velocity_comparison(self.d.velocities(stages=True), self.g, [("Y",self.idx["Y"])], self.s, support=self.c.support)
        yield Plate("fwi_stage_fields",fig,axes,{"chosen":self.d.inversion()["chosen"],"limits_km_s":limits,"section_index":self.idx["Y"]},diagnostic=True)

    def guidance_development(self):
        options=[
            ("Batch objective", ["batch_data","regularizer"], False),
            ("Gradient chain RMS",["vp_gradient_rms","endpoint_gradient_rms","source_data_gradient_rms","source_regularizer_gradient_rms"],True),
            ("Noise source displacement",["source_rms_shift"], False),
            ("Softmax saturation",["q_max_ge_0p99_fraction"],False),
            ("Edge / interior Vp gradients",["edge_vp_gradient_rms","interior_vp_gradient_rms"],True),
            ("Changed voxels",["raw_changed_voxels","effective_changed_voxels"],False),
            ("Measured timing (s)",["seconds","wave_vjp_s","flow_vjp_s"],False),
            ("Peak memory (GiB)",["peak_allocated_bytes","peak_reserved_bytes"],False),
        ]
        labels={"q_max_ge_0p99_fraction":"qmax ≥ 0.99","source_rms_shift":"Source RMS shift","vp_gradient_rms":"Vp",
                "endpoint_gradient_rms":"Endpoint","source_data_gradient_rms":"Source data","source_regularizer_gradient_rms":"Source prior",
                "edge_vp_gradient_rms":"Edge","interior_vp_gradient_rms":"Interior","peak_allocated_bytes":"Allocated",
                "peak_reserved_bytes":"Reserved","seconds":"Full update","wave_vjp_s":"Wave VJP","flow_vjp_s":"Flow VJP"}
        for seed in self.seeds:
            gen=self.d.generation(seed)
            trace=gen["trace"]
            steps=np.arange(1,len(trace)+1)
            boundaries=[i+.5 for i,(a,b) in enumerate(zip(trace,trace[1:]),start=1) if a["stage"]!=b["stage"]]
            figsize=3.9
            for page in range(2):
                fig,axes=setup(self.s,2,2,height=figsize)
                for ax,(title,keys,log) in zip(axes.ravel(),options[4*page:4*(page+1)]):
                    for k in keys:
                        values=np.array([row[k] for row in trace])
                        if k.endswith("_bytes"):
                            values=values/2**30
                        ax.plot(steps,np.where(values>0,values,np.nan) if log else values,label=labels.get(k,k.replace("_"," ")))
                    if log:
                        ax.set_yscale("log")
                    for boundary in boundaries:
                        ax.axvline(boundary,lw=.55,ls=":",color="#7a8794")
                    ax.set(xlabel="Committed update",title=title)
                    ax.legend(loc="best",fontsize=7)
                yield Plate(f"seed{seed}_updates{page+1}",fig,list(axes.ravel()),{"seed":seed,"stage_boundaries":boundaries},diagnostic=True,vector=True)
            fig,axes=setup(self.s,2,2,height=4.3)
            candidates=gen["candidates"]
            names=[r["name"].replace("_step"," · ") for r in candidates]
            for ax,key,label in ((axes[0,0],"total_hard","Full hard objective"),(axes[0,1],"soft_hard_gap","Hard − soft data term")):
                ax.plot(np.arange(len(names)),[r[key] for r in candidates],"o-",ms=3)
                ax.set(xticks=range(len(names)),xticklabels=names,ylabel=label)
                ax.tick_params(axis="x",labelrotation=22)
            for ax,key,title in ((axes[1,0],"q_max_quantiles","Maximum q"),(axes[1,1],"cosine_gap_quantiles","Top-two cosine gap")):
                for q,col in zip((10,50,90,99),np.array([r[key] for r in trace]).T):
                    ax.plot(steps,col,label=f"P{q}")
                ax.set(xlabel="Committed update",title=title)
                ax.legend(loc="best",fontsize=7)
            yield Plate(f"seed{seed}_candidates",fig,list(axes.ravel()),{"seed":seed,"candidate_names":names},diagnostic=True,vector=True)
            fig,axes=setup(self.s,cols=2,height=2.5)
            for group in ("edge","interior"):
                a=[r[f"{group}_changed_voxels"]/r[f"{group}_voxels"] for r in trace]
                axes[0,0].plot(steps,a,label=group.capitalize())
            axes[0,0].set(xlabel="Committed update",ylabel="Fraction of labels changed")
            axes[0,0].legend()
            axes[0,1].plot(steps,np.cumsum([r["flow_nfe"] for r in trace]),color="#3a719b")
            axes[0,1].set(xlabel="Committed update",ylabel="Cumulative Flow calls")
            yield Plate(f"seed{seed}_spatial_resources",fig,list(axes[0]),{"seed":seed},diagnostic=True,vector=True)

    def fine(self):
        identity,data=self.d.fine_grid()
        shot=identity["shot"]
        lines={axis:self.d.survey.line(shot,axis) for axis in "XY"}
        np.testing.assert_array_equal(data["valid_receivers"],self.d.survey.valid[self.d.survey.shot_index(shot)])
        fields={"Coarse":data["coarse"],"Fine":data["fine"],"Fine − coarse":data["fine"]-data["coarse"]}
        plate=self._gather_plate("fine_grid","train",shot,lines,fields,[["Coarse","Fine"],["Fine − coarse"]])
        plate.diagnostic=True
        plate.metadata["fixed_grid_diagnosis"]=identity
        yield plate
        fig, axes=setup(self.s,2,1,height=3.9)
        idx=trace_indices(self.d.survey,shot,lines["X"],self.p["trace_quantiles"])[1]
        plot_trace_comparison({"Coarse":data["coarse"][idx],"Fine":data["fine"][idx]},self.d.time_s,self.s,ax=axes[0,0])
        axes[0,0].legend()
        axes[1,0].plot(self.d.time_s,data["fine"][idx]-data["coarse"][idx],label="Fine − coarse",color="#b75d28")
        axes[1,0].plot(self.d.time_s,data["noise"][idx],label="Realized noise",color="#566785",alpha=.8)
        axes[1,0].set(xlabel="Time (s)",ylabel="Amplitude")
        axes[1,0].legend()
        yield Plate("fine_traces",fig,list(axes[:,0]),{"receiver_id":idx,"shot_id":shot},diagnostic=True,vector=True)

    def raw_codebook(self):
        table=self.d.public["vp_codebook"]/1000
        fig,axes=setup(self.s,height=2.4)
        ax=axes[0,0]
        ax.bar(np.arange(len(table)),table,color=[self.s["category_colors"][str(i)] for i in range(len(table))])
        ax.set(xticks=np.arange(len(table)),xlabel="Raw lithology label",ylabel="Vp (km/s)")
        yield Plate("vp_codebook",fig,[ax],{"raw_classes":list(range(len(table)))},diagnostic=True,vector=True)
        for seed in self.seeds:
            prior=self.d.volumes(seed,"raw")
            effective=self.d.volumes(seed)
            if all(np.array_equal(prior[name].values,effective[name].values) for name in prior):
                continue
            fig,axes=setup(self.s,2,2,height=4.8)
            for row,representations in enumerate((prior,effective)):
                for col,name in enumerate(("Flow-only","Guided")):
                    section=axes[row,col]
                    plot_section(representations[name],self.g,"Y",self.idx["Y"],self.s,ax=section)
                    section.set_title(f"{name} · {'raw' if row==0 else 'effective'}")
            yield Plate(f"seed{seed}_raw_corrections",fig,list(axes.ravel()),{"seed":seed,"Y_index":self.idx["Y"]},diagnostic=True)


BUILDERS = {"P01":"acquisition","P02":"wavelet","P03":"gathers","P04":"enhancements","P06":"velocities",
            "P07":"velocity_errors","P08":"profiles","P09":"fwi_gathers","P10":"traces","P11":"sparse",
            "P12":"reconstructions","P13":"targets","P14":"sections","P15":"errors","P16":"comparison",
            "D01":"fwi_development","D02":"guidance_development","D03":"fine","D04":"raw_codebook"}
