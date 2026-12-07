import numpy as np
import pytest
from src.background_blur.render import Settings, blur_background, focus_from_roi


def test_sharp_foreground_exact_and_foreground_colour_does_not_bleed_into_background():
    rgb = np.zeros((71, 101, 3), np.uint8)
    rgb[:, :50, 0] = 255;rgb[:, 50:, 2] = 255
    z = np.ones((71, 101), np.float32);z[:, 50:] = 4
    out, alpha = blur_background(rgb, z, 1.)
    np.testing.assert_array_equal(out, rgb)
    assert not alpha[:, :50].any() and np.all(alpha[:, 50:] == 1)


def test_background_texture_blurred_and_constant_rgb_preserved():
    pattern = (np.indices((65, 85)).sum(axis=0)%2*255).astype(np.uint8)
    rgb = np.repeat(pattern[..., None], 3, axis=2)
    z = np.full(pattern.shape, 5., np.float32)
    out, alpha = blur_background(rgb, z, 1.)
    assert out[15:-15, 15:-15].std() < rgb[15:-15, 15:-15].std()/10
    assert np.all(alpha == 1)
    constant = np.full_like(rgb, 127)
    np.testing.assert_array_equal(blur_background(constant, z, 1.)[0], constant)


def test_identical_depth_exactly_same_result_and_soft_alpha_monotonic():
    rng = np.random.default_rng(17)
    rgb = rng.integers(0,256,(41,61,3),dtype=np.uint8)
    z = np.tile(np.linspace(.8,5,61,dtype=np.float32),(41,1))
    a,w = blur_background(rgb,z,1.);b,v = blur_background(rgb,z.copy(),1.)
    np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(w,v)
    assert np.all(np.diff(w[20]) >= 0) and np.any((w>0)&(w<1))
    np.testing.assert_array_equal(a[w==0],rgb[w==0])


def test_focus_roi_and_invalid_inputs():
    z=np.full((31,41),2.,np.float32);rgb=np.zeros((*z.shape,3),np.uint8)
    assert focus_from_roi(z,[20,15],5)==2.
    with pytest.raises(ValueError):focus_from_roi(z,[0,0],5)
    for value in [0,-1,np.nan,np.inf]:
        with pytest.raises(ValueError):blur_background(rgb,z,value)
    z[0,0]=0
    with pytest.raises(ValueError):blur_background(rgb,z,1.)
    with pytest.raises(ValueError):Settings(blur_levels=2.5)
    with pytest.raises(ValueError):Settings(inverse_transition_per_m=0)


def test_complete_static_pipeline_shared_focus_replay_and_resealed_image_rejection(tmp_path,monkeypatch):
    from pipelines.background_blur import run as p
    from PIL import Image
    cfg=p.configuration(p.ROOT/'configs/background_blur/static.yaml')
    case=dict(cfg['cases'][0],sample_id='test_0000_mat_0001',matlab_index=1)
    rgb=np.zeros((480,640,3),np.uint8);rgb[:,320:]=[20,80,240]
    raw=np.ones((480,640),np.float32);raw[:,320:]=4.
    bound={}
    for model in cfg['models']:
        setting={'native':str(tmp_path/model/'native'),'c_v3':str(tmp_path/model/'c_v3')}
        cfg['models'][model]=setting
        (tmp_path/model/'c_v3').mkdir(parents=True)
        p.write(tmp_path/model/'c_v3/run_metadata.json',{'kind':'c_v3_evaluation'})
        for name in ['native','c_v3']:
            folder=tmp_path/model/name/'predictions'
            if name=='c_v3':folder=folder/'C_v3'
            folder.mkdir(parents=True)
            path=folder/(case['sample_id']+'.npz');np.savez_compressed(path,depth_m=raw)
            bound[str(path)]=p.sha(path)
    monkeypatch.setattr(p,'identities',lambda cfg:[(case,rgb)])
    monkeypatch.setattr(p,'inputs',lambda *a:bound)
    monkeypatch.setattr(p,'figures',lambda *a:None)
    output=tmp_path/'application'
    p.run(output,cfg)
    report=p.verify(output)
    assert report['rendered_images_replayed']==4 and report['passed']
    rows=p.read(output/'summary.json')['comparisons']
    assert len({r['focus_m'] for r in rows})==1
    assert all(r['mean_absolute_render_change_0_255']==0 for r in rows)
    with pytest.raises(FileExistsError):p.run(output,cfg)
    path=output/case['sample_id']/'depth_pro/C_v3_blur.png'
    Image.fromarray(np.full_like(rgb,127)).save(path)
    with pytest.raises(ValueError,match='Artifact changed'):p.sealed(output)
    record=p.read(output/'run_metadata.json');record['artifacts'][str(path.relative_to(output))]=p.sha(path)
    p.write(output/'run_metadata.json',record)
    p.write(output/'status.json',dict(status='complete',metadata_sha256=p.sha(output/'run_metadata.json')))
    with pytest.raises(ValueError,match='Rendered image replay'):p.verify(output)
