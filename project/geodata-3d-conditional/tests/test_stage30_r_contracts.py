"""Checks for new Stage30-R numerical or evaluation contracts."""

from types import SimpleNamespace

import numpy as np
import torch

from scripts.stage30.flow import Flow
from scripts.stage30.wave import depth_to_xyz, xyz_to_depth
from scripts.stage30_r.continue_source import candidate_better, improved
from scripts.stage30_r.evaluate import contacts, scientific_status
from scripts.stage30_r.grid import Grid, dual_weights
from scripts.stage30_r.objective import Training
from scripts.stage30_r.refine import generate_noise
from scripts.stage30_r.wave import high_bands


def test_xyz_voronoi_weights_and_adjoint():
    assert torch.equal(depth_to_xyz(xyz_to_depth(torch.arange(60).reshape(3,4,5))), torch.arange(60).reshape(3,4,5))
    indices, weights = dual_weights(4,2)
    np.testing.assert_array_equal(indices[3], [1,2])
    np.testing.assert_allclose(weights[3], [.5,.5])
    coarse = torch.full((4,5,6),3000.,dtype=torch.float64)
    coarse[2:] = 4600.
    options = (coarse.shape,(2.,3.,4.),0,0,0,2500.,2,(0.,0.,0.),torch.device("cpu"))
    grid = Grid(2,*options)
    fine = grid.coarse_to_fine(coarse)
    torch.testing.assert_close(fine[:,:,0],torch.full(fine.shape[:2],3000.,dtype=torch.float64))
    assert torch.all(fine[:,:,3]==(0.5/3000.**2+0.5/4600.**2)**(-.5))
    torch.testing.assert_close(Grid(1,*options).coarse_to_fine(coarse),xyz_to_depth(coarse))
    torch.testing.assert_close(grid.coarse_to_fine(torch.full_like(coarse,3125.)),torch.full_like(fine,3125.))
    inputs = coarse.detach().requires_grad_()
    change = torch.randn_like(inputs)
    test = torch.randn_like(fine)
    out, jvp = torch.autograd.functional.jvp(grid.coarse_to_fine, inputs, change)
    vjp, = torch.autograd.grad(grid.coarse_to_fine(inputs), inputs, test)
    torch.testing.assert_close((jvp*test).sum(),(vjp*change).sum(),rtol=1e-11,atol=1e-11)
    np.testing.assert_allclose(grid.spacing,[2.,1.5,1.])


def test_full_training_accumulation_and_four_shot_multiplier():
    class Wave:
        mask = torch.ones((12,2),dtype=torch.bool)

        def forward(self,vp,shot):
            return vp.reshape(2,3)*(shot+.5)

    class Band:
        @staticmethod
        def energy(data,mask,band):
            return data[mask].square().sum(dtype=torch.float64)

    v = torch.arange(6.,dtype=torch.float64).reshape(1,2,3).requires_grad_(True)
    groups = [list(range(i,i+4)) for i in (0,4,8)]
    w = Wave()
    training = Training(w,Band(),range(12),groups,torch.zeros(12,2,3),{"F":200.},"F")
    all_values = sum(training.loss(w.forward(v,k),k,"F") for k in range(12))
    direct, = torch.autograd.grad(all_values,v)
    value, gradient = training.vjp(v,list(range(12)),"F")
    assert value == float(all_values.detach())
    torch.testing.assert_close(gradient,direct)
    four = [training.vjp(v,group,"F")[1] for group in groups]
    torch.testing.assert_close(sum(four)/3,direct)


def test_hard_ste_matches_declared_soft_vjp():
    runtime = object.__new__(Flow)
    runtime.model = SimpleNamespace(embedding=SimpleNamespace(weight=torch.eye(15,dtype=torch.float64)))
    runtime.support = torch.ones((2,2,2),dtype=torch.bool)
    runtime.mask = torch.zeros((1,1,2,2,2),dtype=torch.bool)
    runtime.mask[0,0,0,0,0] = True
    runtime.values = torch.zeros_like(runtime.mask,dtype=torch.int64)
    runtime.reference = 3500.
    runtime.cover = 2500.
    runtime.table = torch.linspace(2500.,6500.,14,dtype=torch.float64)
    runtime.log_table = (runtime.table/runtime.reference).log()
    generator = torch.Generator().manual_seed(42)
    state = torch.randn((1,15,2,2,2),generator=generator,dtype=torch.float64).requires_grad_(True)
    vp, hard, soft, labels, q, _ = runtime.properties(state,.25,"hard_ste")
    assert torch.equal(vp,hard)
    assert hard[0,0,0]==runtime.table[0] and labels[0,0,0]==0
    physical = torch.randn(hard.shape,generator=generator,dtype=torch.float64)
    actual, = torch.autograd.grad(vp,state,physical,retain_graph=True)
    expected, = torch.autograd.grad(soft,state,physical*hard/soft)
    assert actual.norm()>0
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(q[:,0,0,0],torch.eye(14,dtype=q.dtype)[0])


def test_contact_type_and_cross_m0():
    rock = np.full((3,3,3),2,dtype=int)
    rock[0] = 1
    s = np.ones_like(rock,dtype=bool)
    u = s.copy()
    u[0] = False
    c = contacts(rock,s,u)
    assert set(c)=={"1_2"}
    np.testing.assert_array_equal(c["1_2"][:,0],np.repeat(.5,9))
    u[1,1,1] = False
    assert len(contacts(rock,s,u)["1_2"])==8


def test_r2_plan_two_noise_and_split_independence():
    config = {"bands":{"L":[.5,1,2.5,3],"M":[.5,1,4,5],"H":[.5,1,6,8]},
              "noise_seed":30032,"noise_seed_namespace":302,"snr_db":30.,"snr_tolerance_db":.01}
    bands = high_bands({"record_count":101,"record_dt_s":.008},config)
    signal = np.tile(np.sin(2*np.pi*3*np.arange(101)*.008).astype(np.float32),(5,4,1))
    bg = np.zeros_like(signal[:4])
    mask = np.ones((5,4),dtype=bool)
    all_data = generate_noise(signal,bg,mask,list(range(4)),bands,config,1e-12)
    alternate = signal.copy()
    alternate[4] *= 25
    alt = generate_noise(alternate,bg,mask,list(range(4)),bands,config,1e-12)
    assert all_data[3] == alt[3]
    np.testing.assert_array_equal(all_data[2],alt[2])
    assert abs(all_data[3]["snr_train_h_db"]-30)<.01
    raw = np.random.default_rng(np.random.SeedSequence([30032,302])).standard_normal(signal.shape)
    filtered_once = bands.filter(torch.from_numpy(raw),"H")
    np.testing.assert_allclose(filtered_once.numpy() * all_data[3]["alpha"],all_data[2],rtol=0,atol=1e-20)


def test_selection_and_science_priority():
    cfg = {"relative_decrease":1e-6,"absolute_decrease_near_zero":1e-10,"near_zero_objective":1e-4,"tie_relative":1e-8}
    assert improved(.22,.21,cfg)
    assert not improved(.22,.22-1e-8,cfg)
    assert not candidate_better(.22,.22-1e-10,cfg)
    eval_cfg = {"common_miou_gain":.02,"truth_miou_gain":.03,"accuracy_max_drop":.005,"structure_gain":.02,
                "structure_max_drop":.02,"assd_relative_gain":.1,"assd_relative_max_increase":.1,"heldout_relative_gain":.05,"ceiling":.98}
    before = {"miou":.40,"truth_miou":.5,"accuracy":.8,"target_iou":.7,"boundary_f1":.6,"assd_m":50,"condition_fraction":1}
    after = {**before,"miou":.43,"boundary_f1":.63}
    assert scientific_status(before,after,1.,.91,eval_cfg)["status"]=="POSITIVE"
    assert scientific_status(before,after,1.,1.,eval_cfg)["status"]=="MIXED"
    assert scientific_status(before,after,1.,.91,eval_cfg,limited=True)["status"]=="RESOURCE_LIMITED"
    assert scientific_status(before,before,1.,1.,eval_cfg)["status"]=="NEGATIVE"
