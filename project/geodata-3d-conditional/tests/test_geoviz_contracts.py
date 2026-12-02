from pathlib import Path
import subprocess
import sys

import numpy as np
import pyvista as pv

from geoviz.comparison import contact_faces, occurrence_frequency, paired_changes, target_geometry
from geoviz.contracts import DisplaySpec, GatherData, Geometry, SurveyData, VolumeData
from geoviz.coordinates import section_data, vtk_grid
from geoviz.geology import camera_pose, visible_surface
from geoviz.seismic import display_values, trace_indices
from geoviz.styles import cutaway_keep, historical_palette


def test_asymmetric_nodal_cell_roundtrip(tmp_path):
    g = Geometry.uniform((3, 4, 5), (-5, 8, -20), (2, 3, 6))
    values = np.arange(60).reshape(g.shape).astype(np.int16)
    label = VolumeData(values, "categorical", name="raw")
    path = tmp_path / "cells.vtr"
    vtk_grid(label, g).save(path)
    data = pv.read(path)
    np.testing.assert_array_equal(data.cell_data["raw"].reshape(g.shape, order="F"), values)
    plan, edges, names = section_data(label, g, "Y", 2)
    assert plan[4, 1] == values[1, 2, 4] and names == ["X", "Z"]
    assert tuple(data.bounds) == g.bounds
    assert tuple(g.edges[2][[0, -1]]) == (-20, 4)
    cloud = vtk_grid(VolumeData(values.astype(float), "continuous", "m/s", "vp"), g)
    assert len(cloud.point_data["vp"]) == 60
    np.testing.assert_array_equal(cloud.z, g.axes[2])


def test_exposed_voxels_fixed_cut_and_interfaces():
    shape = (5, 4, 3)
    g = Geometry.uniform(shape, (0, -6, 7), (3, 4, 2))
    volume = np.zeros(shape, dtype=np.int8)
    volume[2:] = 1
    keep = cutaway_keep(shape, .5)
    assert not keep[3, 1].any() and keep[2, 1].all() and keep[3, 2].all()
    shown = visible_surface(VolumeData(volume, "categorical"),g,keep)
    assert set(shown.cell_data["value"]) == {0, 1}
    assert set(historical_palette()) == set(range(-1, 14))
    holes = contact_faces(volume,g,0,1)
    assert holes.shape == (12, 4, 3)
    np.testing.assert_array_equal(holes[:,:,0],4.5)
    view={"direction":[1.72,-1.35,1.38],"parallel_scale_fraction":.86,"viewport_px":[1500,1280],"cut_fraction":.5}
    assert camera_pose(g,view)["display_bounds_m"] == list(g.bounds)


def test_record_line_tie_order_mask_and_identity():
    grid = np.array([[x,y,7] for x in (-7,0,10) for y in (-2,2)])
    s=SurveyData(np.array([[0,0,7], [4,0,7]]),grid,np.array([[1,1,0,1,1,1],[1,1,1,1,1,1]],dtype=bool),
                 np.array([5,8]),np.array([10,11,12,13,14,15]),(5,),(8,))
    line=s.line(5,"X")
    np.testing.assert_array_equal(line,[0,2,4])
    assert 2 not in trace_indices(s,5,line)
    a=np.arange(15,dtype=np.float32).reshape(3,5)
    copy=a.copy()
    gather=GatherData(a,np.arange(5)*.008,grid[line,0],s.valid[0,line],5,s.receiver_ids[line],"X")
    encoded,t=display_values(gather,DisplaySpec(window_s=(.008,.024)))
    assert np.isnan(encoded[1]).all() and len(t)==3
    np.testing.assert_array_equal(a,copy)


def test_multi_interval_thickness_and_common_domain():
    g = Geometry.uniform((2,2,5), (0,0,0), (1,1,2))
    a = np.zeros(g.shape,dtype=np.int8)
    a[0,0,[0,2,4]] = 2
    m=target_geometry(a,g,2)
    assert m["segments"][0,0]==3 and m["total_thickness_m"][0,0]==4
    assert m["upper_outer_m"][0,0]==8 and not m["present"][1,0]
    u = np.zeros(g.shape,dtype=bool)
    u[0,0,0] = True
    b = np.zeros_like(a)
    assert paired_changes(a,b,a,u)[0,0,0] == 1
    assert paired_changes(a,b,a,u)[1,0,0] == -1
    freq,info=occurrence_frequency([a,b],2)
    assert freq[0,0,0]==.5 and info["sample_count"]==2


def test_independent_import_of_public_modules():
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable,"-c", "import sys, geoviz; assert 'torch' not in sys.modules; assert 'deepwave' not in sys.modules"],
                   cwd=root,check=True)
