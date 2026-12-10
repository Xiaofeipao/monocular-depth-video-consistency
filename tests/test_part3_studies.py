"""补充实验的科学目标、经典公式、诊断失效与来源保护回归。"""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import cv2
from src.part3_b.estimators import weighted_median, fit_rules, calibration_values
from src.part3_c.controls import guided_log, apply
from src.common.provenance import refinement_comparison as s
from pipelines.part3_b import direction_b as b
from src.common.provenance import refinement_protocol as c


def test_absrel_weighted_median_minimizes_image_macro_objective():
    # 两图像素数不同；每图先平均。像素池化会给出不同结果。
    ratios=[np.array([.5]),np.array([2.,2.,2.,2.])]
    values=np.concatenate([1/a for a in ratios])
    weights=np.concatenate([a/len(a) for a in ratios])
    scale=weighted_median(values,weights)
    assert scale==.5
    objective=lambda x:np.mean([np.mean(abs(x*a-1)) for a in ratios])
    for x in np.linspace(.1,3,100):assert objective(scale)<=objective(x)+1e-12
    assert weighted_median(np.array([1.,2.]),np.ones(2))==1.
    with pytest.raises(ValueError):weighted_median([1.,2.],[1.,0.])


def test_log_mean_and_median_are_distinct_and_full_development_required():
    rows=[dict(median_log_ratio=x,mean_log_ratio=x) for x in [0.,0.,np.log(8)]]
    rules=fit_rules(rows,np.array([1.,2.,3.]),np.ones(3),expected_images=3)
    assert rules['B_median_log']==1
    assert rules['B_mean_log']==pytest.approx(2)
    with pytest.raises(ValueError):fit_rules(rows,np.ones(3),np.ones(3))
    gt=np.array([[.001,10.,2.,np.nan]],np.float32)
    p,g=calibration_values(np.ones((1,4)),gt)
    assert p.tolist()==[1.] and g.tolist()==[2.]


def test_classical_constant_and_constant_guidance_closed_form():
    depth=np.full((9,11),3.,np.float32);rgb=np.full((9,11,3),127,np.uint8)
    cfg=dict(gaussian=dict(radius=2,sigma=1.5),guided=dict(radius=2,epsilon=.01))
    for method in ('Gaussian_log','RGB_guided_log'):
        np.testing.assert_allclose(apply(method,depth,rgb,cfg),depth,rtol=1e-6)
    z=np.linspace(.5,6,99).reshape(9,11).astype(np.float32)
    expected=np.exp(cv2.boxFilter(cv2.boxFilter(np.log(z.astype(np.float64)),-1,(5,5),
        borderType=cv2.BORDER_REPLICATE),-1,(5,5),borderType=cv2.BORDER_REPLICATE))
    np.testing.assert_allclose(guided_log(z,rgb),expected,rtol=1e-6)
    with pytest.raises(ValueError):guided_log(z*0,rgb)


def test_colored_guided_matches_slow_window_definition():
    # 独立逐像素窗口回归，避免只测同一向量化实现。
    rng=np.random.default_rng(8);rgb=rng.integers(0,256,(5,6,3),dtype=np.uint8)
    z=rng.uniform(1,4,(5,6)).astype(np.float32);I=rgb.astype(float)/255;p=np.log(z)
    padI=np.pad(I,((1,1),(1,1),(0,0)),mode='edge');padp=np.pad(p,1,mode='edge')
    a=np.zeros_like(I);bias=np.zeros_like(p)
    for y in range(5):
        for x in range(6):
            block=padI[y:y+3,x:x+3].reshape(-1,3);target=padp[y:y+3,x:x+3].ravel()
            mi=block.mean(0);mp=target.mean()
            cov=(block-mi).T@(block-mi)/9+.02*np.eye(3)
            a[y,x]=np.linalg.solve(cov,((block-mi)*(target-mp)[:,None]).mean(0))
            bias[y,x]=mp-a[y,x]@mi
    pa=np.pad(a,((1,1),(1,1),(0,0)),mode='edge');pb=np.pad(bias,1,mode='edge')
    expected=np.zeros_like(p)
    for y in range(5):
        for x in range(6):expected[y,x]=np.exp(pa[y:y+3,x:x+3].mean((0,1))@I[y,x]+pb[y:y+3,x:x+3].mean())
    np.testing.assert_allclose(guided_log(z,rgb,1,.02),expected,rtol=1e-6)










def test_fit_all_795_synthetic_predictions_and_refit(mini):
    import hashlib
    tmp,source,Dataset=mini
    cfg,base,mc=s.config('b','depth_pro');cfg['development_root']=str(tmp/'b')
    base['models']['depth_pro']['baseline']=str(source)
    development=Path(cfg['development_root'])/'depth_pro/development_v1'
    rec=c.begin(development,'b_development',base,'depth_pro',{})
    (development/'predictions').mkdir()
    rows=[]
    for i in range(795):
        sample=Dataset(True).get_test_sample(i);key=c.development_stem(sample)
        path=development/'predictions'/(key+'.npz')
        np.savez_compressed(path,depth_m=np.full((41,61),2.,np.float32))
        rows.append(dict(sample_id=key,position=i,matlab_index=sample.matlab_index_1based,
            rgb_sha256=hashlib.sha256(sample.rgb.tobytes()).hexdigest(),prediction_sha256=c.sha(path)))
    c.write_csv(development/'predictions.csv',rows);c.seal(development,rec,formal_complete=True)
    ref=development.parent/'frozen_scale_v1'
    rec=c.begin(ref,'b_frozen_scale',base,'depth_pro',{},parents=[development])
    c.write_json(ref/'frozen_scale.json',dict(scale=1.5));c.seal(ref,rec,formal_complete=True)
    output=tmp/'new_fit';b.fit(output,cfg,base,mc,'depth_pro')
    report=b.verify(output,cfg,base,mc,'depth_pro')
    assert report['all_three_scales_refitted'] and report['formal_complete']
    assert len(c.read_csv(output/'development_statistics.csv'))==795
    for scale in c.read_json(output/'frozen_scales.json')['scales'].values():assert scale==pytest.approx(1.5,rel=1e-6)
    assert c.read_json(output/'run_metadata.json')['test_images_used_for_fitting']==0


@pytest.fixture
def mini(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'CROP',np.s_[:,:])
    def valid(z):
        assert z.dtype==np.float32 and z.shape==(41,61)
        assert np.isfinite(z).all() and (z>0).all();return z
    monkeypatch.setattr(c,'valid_depth',valid)
    class Dataset:
        def __init__(self,dev):
            self.dev=dev
            self.file={k:np.ones((654,61,41),np.uint8) for k in ('labels','instances')}
        def __len__(self):return 795 if self.dev else 654
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def get_test_sample(self,i):
            return SimpleNamespace(test_position=i,matlab_index_1based=i+(2000 if self.dev else 1),
                rgb=np.zeros((41,61,3),np.uint8),depth_m=np.full((41,61),3.,np.float32),scene='s'+str(i%2))
    monkeypatch.setattr(c,'dataset',lambda mc,development=False:Dataset(development))
    monkeypatch.setattr(c,'resources',lambda *a:{})
    def score(z,gt,boundary=True):
        value=float(np.mean(abs(z-gt)/gt));r={k:value for k in c.METRICS[:-1]};r['valid_pixels']=z.size
        if boundary:r['si_boundary_f1']=.5
        return r
    monkeypatch.setattr(c,'score',score)
    source=tmp_path/'baseline';(source/'predictions').mkdir(parents=True)
    baseline={}
    for i in range(2):
        sample=Dataset(False).get_test_sample(i);key=c.stem(sample)
        z=np.full((41,61),2.,np.float32);np.savez_compressed(source/'predictions'/(key+'.npz'),depth_m=z)
        baseline[key]=dict(sample_id=key,**score(z,sample.depth_m))
    c.write_csv(source/'metrics_per_image.csv',list(baseline.values()))
    monkeypatch.setattr(c,'baseline_files',lambda *a:(source,baseline,{}))
    return tmp_path,source,Dataset


def test_b_saved_arrays_gt_replay_and_no_overwrite(mini):
    tmp,source,_=mini;cfg,base,mc=s.config('b','depth_pro');base['models']['depth_pro']['baseline']=str(source)
    frozen=tmp/'fit';record=s.begin(frozen,'study_b_fit',cfg,'depth_pro',{},development_images=795)
    c.write_json(frozen/'frozen_scales.json',dict(scales={m:1.5 for m in b.METHODS}))
    s.seal(frozen,record,True)
    out=tmp/'eval';b.evaluate(out,frozen,cfg,base,mc,'depth_pro',2)
    assert b.verify(out,cfg,base,mc,'depth_pro')['passed']
    with pytest.raises(FileExistsError):b.evaluate(out,frozen,cfg,base,mc,'depth_pro',2)
    file=out/'predictions/B_absrel/test_0000_mat_0001.npz'
    np.savez_compressed(file,depth_m=np.full((41,61),5.,np.float32))
    with pytest.raises(ValueError,match='Artifact changed'):b.verify(out,cfg,base,mc,'depth_pro')
