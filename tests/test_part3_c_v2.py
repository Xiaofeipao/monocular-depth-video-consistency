"""C v2的真正收窄、纹理保护、独立开发协议及保存/核验门禁。"""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import cv2
import numpy as np
import pytest
from src.part3_c_v2.refine import Parameters, refine
from pipelines.part3_c_v2 import common as v, direction_c as pipeline
from src.common.provenance import refinement_protocol as c
from src.common.provenance import refinement_comparison as study
from src.common.metrics.scale_boundary import profile_shape


def test_constant_depth_and_texture_cannot_create_a_depth_step():
    rng = np.random.default_rng(9)
    rgb = rng.integers(0, 256, (43, 59, 3), dtype=np.uint8)
    z = np.full(rgb.shape[:2], 2., np.float32)
    for method in ('C_v2', 'C_v2_no_sharpen', 'C_v2_no_RGB'):
        out, maps = refine(z, rgb, method=method, return_diagnostics=True)
        np.testing.assert_array_equal(out, z)
        assert not maps['gate'].any()


def test_blurred_step_narrows_including_without_rgb_and_respects_raw_bounds():
    gt = np.full((81, 121), 2., np.float32);gt[:, 61:] = 4.
    rgb = np.zeros((*gt.shape, 3), np.uint8);rgb[:, 61:] = 255
    z = np.exp(cv2.GaussianBlur(np.log(gt), (15, 15), 2)).astype(np.float32)
    baseline = profile_shape(z[40], 10, 1.05)
    for method in ('C_v2', 'C_v2_no_RGB'):
        out, maps = refine(z, rgb, return_diagnostics=True, method=method)
        shape = profile_shape(out[40], 10, 1.05)
        assert shape['width_10_90_px'] < baseline['width_10_90_px']-.5
        assert abs(shape['midpoint_index']-baseline['midpoint_index']) < .4
        assert out.min() >= z.min()-1e-6 and out.max() <= z.max()+1e-6
        assert abs(maps['log_change']).max() <= .04+1e-6
        no_sharpen = refine(z, rgb, method='C_v2_no_sharpen')
        assert shape['width_10_90_px'] < profile_shape(no_sharpen[40], 10, 1.05)['width_10_90_px']
    # RGB is auxiliary location evidence, not a mandatory hard gate.
    flat_rgb = np.full_like(rgb, 127)
    out = refine(z, flat_rgb)
    assert profile_shape(out[40], 10, 1.05)['width_10_90_px'] < baseline['width_10_90_px']


def test_weak_depth_step_is_not_excluded_by_the_old_ten_percent_support():
    z = np.full((71, 111), 2., np.float32);z[:, 56:] = 2.16
    z = np.exp(cv2.GaussianBlur(np.log(z), (15, 15), 2)).astype(np.float32)
    rgb = np.zeros((*z.shape, 3), np.uint8);rgb[:, 56:] = 255
    out, maps = refine(z, rgb, return_diagnostics=True)
    assert maps['gate'].max() > .1
    assert profile_shape(out[35], 10, 1.02)['width_10_90_px'] < profile_shape(z[35], 10, 1.02)['width_10_90_px']


def test_ramp_and_sharp_step_are_preserved_and_geometry_is_scale_equivariant():
    ramp = np.tile(np.exp(np.linspace(0, .7, 121)), (81, 1)).astype(np.float32)
    rgb = np.zeros((*ramp.shape, 3), np.uint8);rgb[:, 61:] = 255
    out, maps = refine(ramp, rgb, return_diagnostics=True)
    np.testing.assert_allclose(out[14:-14, 14:-14], ramp[14:-14, 14:-14], rtol=2e-6)
    assert maps['gate'][14:-14, 14:-14].max() < 1e-5
    z = np.ones_like(ramp)*2;z[:, 61:] = 4
    np.testing.assert_array_equal(refine(z, rgb), z)
    z = np.exp(cv2.GaussianBlur(np.log(z), (15, 15), 2)).astype(np.float32)
    np.testing.assert_allclose(refine(3*z, rgb), 3*refine(z, rgb), rtol=3e-5, atol=2e-6)


def test_rgb_alignment_is_bounded_and_non_rgb_ablation_really_removes_it():
    z = np.full((81, 121), 2., np.float32);z[:, 63:] = 4
    z = np.exp(cv2.GaussianBlur(np.log(z), (15, 15), 2)).astype(np.float32)
    rgb = np.zeros((*z.shape, 3), np.uint8);rgb[:, 61:] = 255
    _, full = refine(z, rgb, return_diagnostics=True)
    _, absent = refine(z, rgb, method='C_v2_no_RGB', return_diagnostics=True)
    assert abs(full['rgb_shift_px']).max() <= .35+1e-6
    assert abs(full['rgb_shift_px']).max() > .01
    assert not absent['rgb_shift_px'].any()


def test_invalid_inputs_and_parameters_are_rejected():
    z = np.ones((31, 41), np.float32);rgb = np.zeros((*z.shape, 3), np.uint8)
    for value in (0., -1., np.nan, np.inf):
        bad = z.copy();bad[0, 0] = value
        with pytest.raises(ValueError):refine(bad, rgb)
    for args in [dict(gain=1), dict(max_log_change=0), dict(support_radius=2.5), dict(rgb_alignment_weight=2)]:
        with pytest.raises(ValueError):Parameters(**args)
    with pytest.raises(ValueError):refine(z, rgb.astype(float))
    with pytest.raises(ValueError):refine(z, rgb, method='RAW')


def test_scene_partition_is_shared_and_disjoint_not_random_images():
    cfg, _, _, _ = v.configuration(c.ROOT/'configs/part3_c_v2/direction_c.yaml', 'depth_pro')
    data = [SimpleNamespace(scene='scene'+str(i//3), test_position=i, matlab_index_1based=i+1)
            for i in range(30)]
    rows = v.partition(data, cfg)
    assert rows == v.partition(data, cfg)
    tune = {r['scene'] for r in rows if r['subset'] == 'tune'}
    val = {r['scene'] for r in rows if r['subset'] == 'validation'}
    assert len(tune) == 8 and len(val) == 2 and not tune & val


def test_selection_uses_one_common_support_and_never_replaces_with_raw():
    rows = []
    profiles = []
    for m, si, width in [('RAW', .8, 2.), ('a', .2, 3.), ('b', .3, 2.5)]:
        rows.append(dict(sample_id='one', method=m, si_boundary_f1=si, primary_f1=.5,
                         texture_spurious_fraction=.01))
        profiles.append(dict(sample_id='one', profile_id=0, method=m, scene='s',
                             status='measurable', width_10_90_px=width))
    selected = v.rank_candidates(rows, profiles, ['a', 'b'])
    assert selected['selected'] == 'b'  # RAW better, still show actual method.
    profiles[-1]['status'] = 'weak_contrast'
    with pytest.raises(ValueError, match='common measurable'):v.rank_candidates(rows, profiles, ['a', 'b'])


def test_summary_comparison_allows_small_float_changes_but_not_wrong_method():
    v.equivalent(dict(selected='a', means=[.123456789], status=True),
                 dict(selected='a', means=[.123456790], status=True))
    with pytest.raises(ValueError):v.equivalent(dict(selected='a'), dict(selected='b'))
    with pytest.raises(AssertionError):v.equivalent(dict(value=.1), dict(value=.2))
    with pytest.raises(ValueError):v.equivalent(dict(status=True), dict(status=1))


def test_sources_do_not_require_the_removed_algorithm():
    assert not any('part3_c_v3' in name for name in v.sources())
    assert any('part3_c_v2' in name for name in v.sources())
    assert 'v2_root' not in v.configuration(c.ROOT/'configs/part3_c_v2/direction_c.yaml', 'depth_pro')[0]


def test_provenance_no_overwrite_subset_rejected_and_tampering_detected(tmp_path):
    cfg, _, _, _ = v.configuration(c.ROOT/'configs/part3_c_v2/direction_c.yaml', 'depth_pro')
    output = tmp_path/'subset'
    record = v.begin(output, 'c_v2_development', cfg, 'depth_pro', {})
    c.write_json(output/'test.json', {'truth': True})
    v.seal(output, record, False)
    assert not v.checked(output, full=False)['formal_complete']
    with pytest.raises(ValueError, match='Subset'):v.checked(output)
    with pytest.raises(FileExistsError):v.begin(output, 'c_v2_development', cfg, 'depth_pro', {})
    c.write_json(output/'test.json', {'truth': False})
    with pytest.raises(ValueError, match='artifact changed'):v.checked(output, full=False)


@pytest.fixture
def mini(tmp_path, monkeypatch):
    """Synthetic split still exercises the full pipeline; never a real benchmark."""
    monkeypatch.setattr(c, 'CROP', np.s_[:, :])
    def valid(z):
        assert z.dtype == np.float32 and z.shape == (61, 101)
        assert np.isfinite(z).all() and (z > 0).all()
        return z
    monkeypatch.setattr(c, 'valid_depth', valid)
    gt = np.full((61, 101), 2., np.float32);gt[:, 51:] = 4
    rgb = np.zeros((*gt.shape, 3), np.uint8);rgb[:, 51:] = 255
    raw = np.exp(cv2.GaussianBlur(np.log(gt), (15, 15), 2)).astype(np.float32)
    class Dataset:
        def __init__(self, development=False):
            self.test_indices_1based = np.array([101, 102, 103, 104] if development else [1, 2])
            self.development = development
            labels = np.ones(gt.shape, np.uint8);labels[:, 51:] = 2
            self.file = {name: np.stack([labels.T]*104) for name in ('labels', 'instances')}
        def __len__(self):return len(self.test_indices_1based)
        def __enter__(self):return self
        def __exit__(self, *a):pass
        def get_test_sample(self, i):
            return SimpleNamespace(test_position=i, matlab_index_1based=int(self.test_indices_1based[i]),
                                   scene=('dev' if self.development else 'test')+str(i%2),
                                   rgb=rgb.copy(), depth_m=gt.copy())
    monkeypatch.setattr(c, 'dataset', lambda mc, development=False: Dataset(development))
    monkeypatch.setattr(c, 'resources', lambda *a: {})
    def score(z, gt, boundary=True):
        scores = dict(c.compute_depth_metrics(z, gt, min_depth=.001, max_depth=10.))
        if boundary:scores['si_boundary_f1'] = float(np.mean(abs(np.diff(z, axis=1))))
        return scores
    monkeypatch.setattr(c, 'score', score)
    cfg, base, mc, diagnostic = v.configuration(c.ROOT/'configs/part3_c_v2/direction_c.yaml', 'depth_pro')
    cfg['bootstrap_resamples'] = 10
    cfg['case_positions'] = []
    base['models']['depth_pro']['baseline'] = str(tmp_path/'native')
    source = Path(base['models']['depth_pro']['baseline']);(source/'predictions').mkdir(parents=True)
    for i in range(2):
        sample = Dataset().get_test_sample(i)
        np.savez_compressed(source/'predictions'/(c.stem(sample)+'.npz'), depth_m=raw)
    return cfg, base, mc, diagnostic, Dataset, raw, rgb, source


def test_full_synthetic_development_freeze_evaluation_replay(mini, tmp_path, monkeypatch):
    cfg, base, mc, diagnostic, Dataset, raw, rgb, source = mini
    prepared = tmp_path/'prepared'
    development_predictions = tmp_path/'development_arrays';development_predictions.mkdir()
    (development_predictions/'predictions').mkdir()
    rows = v.partition([Dataset(True).get_test_sample(i) for i in range(4)], cfg)
    for row in rows:
        path = development_predictions/'predictions'/(row['sample_id']+'.npz')
        np.savez_compressed(path, depth_m=raw)
        row.update(prediction_sha256=c.sha(path), rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
    record = v.begin(prepared, 'c_v2_prepared', cfg, 'depth_pro', {}, development_predictions=str(development_predictions))
    c.write_csv(prepared/'development_manifest.csv', rows);v.seal(prepared, record, True)
    dev = tmp_path/'development'
    pipeline.develop(dev, prepared, cfg, mc, diagnostic, 'depth_pro')
    assert pipeline.verify(dev, cfg, base, mc, diagnostic, 'depth_pro')['passed']
    frozen = tmp_path/'frozen';pipeline.freeze(frozen, dev, cfg, 'depth_pro')
    assert c.read_json(frozen/'frozen_parameters.json')['test_images_used_for_selection'] == 0
    assert pipeline.verify(frozen, cfg, base, mc, diagnostic, 'depth_pro')['passed']
    monkeypatch.setattr(c, 'baseline_files', lambda *a: (source, {}, {}))
    assert not (tmp_path/'v1_results').exists()
    out = tmp_path/'evaluation'
    pipeline.evaluate(out, frozen, cfg, base, mc, diagnostic, 'depth_pro', 2)
    assert pipeline.verify(out, cfg, base, mc, diagnostic, 'depth_pro')['passed']
    assert len(c.read_csv(out/'per_image.csv')) == 12
    assert not c.read_json(out/'run_metadata.json')['formal_complete']
    for method in ('Gaussian_log','RGB_guided_log','C_v2','C_v2_no_sharpen','C_v2_no_RGB'):
        assert len(list((out/'predictions'/method).glob('*.npz'))) == 2
    assert set(r['method'] for r in c.read_csv(out/'per_image.csv'))==set(v.METHODS)
    assert 'C' not in v.METHODS
    # Re-sealing a forged array does not bypass numerical replay.
    path = out/'predictions/C_v2/test_0000_mat_0001.npz'
    np.savez_compressed(path, depth_m=np.full((61, 101), 5., np.float32))
    record = c.read_json(out/'run_metadata.json')
    record['artifacts'][str(path.relative_to(out))] = c.sha(path)
    c.write_json(out/'run_metadata.json', record)
    c.write_json(out/'status.json', dict(status='subset_complete', metadata_sha256=c.sha(out/'run_metadata.json')))
    with pytest.raises(AssertionError):pipeline.verify(out, cfg, base, mc, diagnostic, 'depth_pro')
    # Re-sealing a changed parameter cannot bypass the tune-selection binding.
    path = frozen/'frozen_parameters.json'
    chosen = c.read_json(path);chosen['parameters']['gain'] = 2.7;c.write_json(path, chosen)
    record = c.read_json(frozen/'run_metadata.json');record['artifacts']['frozen_parameters.json'] = c.sha(path)
    c.write_json(frozen/'run_metadata.json', record)
    c.write_json(frozen/'status.json', dict(status='complete', metadata_sha256=c.sha(frozen/'run_metadata.json')))
    with pytest.raises(ValueError, match='Frozen parameters'):
        pipeline.verify(frozen, cfg, base, mc, diagnostic, 'depth_pro')


def test_dual_target_priority_is_declared_and_does_not_hide_failed_candidates():
    rows=[];profiles=[]
    for method, si, width, f1, texture in [('RAW',.4,4.,.5,.01),('a',.5,3.,.3,.1),('b',.6,5.,.9,.001)]:
        rows.append(dict(sample_id='one',method=method,si_boundary_f1=si,primary_f1=f1,texture_spurious_fraction=texture))
        profiles.append(dict(sample_id='one',profile_id=0,method=method,scene='s',status='measurable',width_10_90_px=width))
    result=v.rank_candidates(rows,profiles,['a','b'])
    assert result['selected']=='a' and result['any_dual_target_candidate']
    assert {r['candidate'] for r in result['ranking']}=={'a','b'}


def test_configuration_and_source_graph_have_no_v1_task_dependency():
    cfg,base,mc,diagnostic=v.configuration(c.ROOT/'configs/part3_c_v2/direction_c.yaml','depth_pro')
    assert 'base_config' not in cfg and 'diagnostics_reference' not in cfg
    assert 'C' not in cfg['methods'] and len(cfg['methods'])==6
    assert not any(name.startswith(('src/part3_c/','pipelines/part3_c/','configs/part3_c/','scripts/part3_c/')) for name in v.sources())
    for folder in ['src/part3_c_v2','pipelines/part3_c_v2']:
        for path in (c.ROOT/folder).glob('*.py'):
            text=path.read_text()
            assert 'from src.part3_c.' not in text and 'from pipelines.part3_c ' not in text
            assert "'outputs/part3/direction_c/'" not in text


def test_unregistered_source_change_is_not_accepted_as_analysis_reorganization(tmp_path, monkeypatch):
    cfg, _, _, _ = v.configuration(c.ROOT/'configs/part3_c_v2/direction_c.yaml', 'depth_pro')
    output=tmp_path/'source_guard'
    record=v.begin(output,'c_v2_prepared',cfg,'depth_pro',{})
    v.seal(output,record,True)
    changed=dict(v.sources())
    changed['src/part3_c_v2/unregistered.py']='0'*64
    monkeypatch.setattr(v,'sources',lambda:changed)
    with pytest.raises(ValueError,match='scientific sources changed'):
        v.checked(output)
