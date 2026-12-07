"""版本改名必须区分原方法、已删对照与真实现存文件摘要。"""
import json
from pathlib import Path
import pytest
from src.common.provenance import c_revision as h


@pytest.fixture
def revision(tmp_path,monkeypatch):
    monkeypatch.setattr(h,'ROOT',tmp_path)
    p=tmp_path/'registry.json';monkeypatch.setattr(h,'MANIFEST',p)
    old=b'old source';new=b'new source'
    target=tmp_path/'src/part3_c_v2/refine.py';target.parent.mkdir(parents=True);target.write_bytes(new)
    import hashlib
    digest=lambda v:hashlib.sha256(v).hexdigest()
    snapshot=tmp_path/'snapshots'/digest(old);snapshot.parent.mkdir();snapshot.write_bytes(old)
    cfg=dict(moves={'src/part3_c_v3':'src/part3_c_v2','outputs/part3/direction_c_v3':'outputs/part3/direction_c_v2'},
             snapshot_root='snapshots',approved_current={'src/part3_c_v2/refine.py':digest(new)},
             retired_inputs={'outputs/part3/direction_c_v2/model/frozen/file.json':digest(b'deleted')},
             retired_roots=['outputs/part3/direction_c_v2'],source_groups=[])
    p.write_text(json.dumps(cfg));h._settings.cache_clear()
    return tmp_path,cfg,target,digest(old),snapshot


def test_source_revision_checks_archived_bytes_and_current_binding(revision):
    root,cfg,target,old,_=revision
    assert h.verify_identity(root/'src/part3_c_v3/refine.py',old)==target
    assert h.digest(target)!=old
    target.write_text('unauthorized')
    with pytest.raises(ValueError,match='binding'):h.verify_identity(root/'src/part3_c_v3/refine.py',old)


def test_deleted_old_input_does_not_shadow_new_file_at_same_path(revision):
    root,cfg,_,_,_=revision
    path=root/'outputs/part3/direction_c_v2/model/frozen/file.json';path.parent.mkdir(parents=True);path.write_text('retained')
    assert h.verify_identity(path,h.digest(path))==path
    with pytest.raises(FileNotFoundError):h.verify_identity(path,cfg['retired_inputs'][str(path.relative_to(root))])
    with pytest.raises(ValueError,match='Retained input'):h.verify_identity(path,'0'*64)


def test_active_view_drops_only_retired_comparator_not_live_parent(revision):
    root,*_=revision
    record=dict(kind='c_v3_frozen',config=dict(protocol='part3_c_local_compression_v3',v2_root='deleted',
        output_root='outputs/part3/direction_c_v3',methods=['RAW','C_v2','C_v3','C_v3_no_RGB']),
        parents=[str(root/'outputs/part3/direction_c_v3/model/development'),str(root/'outputs/part3/direction_c_v2/model/frozen')])
    original=json.dumps(record,sort_keys=True)
    viewed=h.active_record(record)
    assert viewed['config']['methods']==['RAW','C_v2','C_v2_no_RGB']
    assert viewed['parents']==[str(root/'outputs/part3/direction_c_v2/model/development')]
    assert json.dumps(record,sort_keys=True)==original


def test_symlink_snapshot_rejected(revision,tmp_path):
    root,_,_,old,snapshot=revision
    outside=tmp_path/'external';outside.write_bytes(snapshot.read_bytes());snapshot.unlink();snapshot.symlink_to(outside)
    with pytest.raises(ValueError,match='snapshot'):h.verify_identity(root/'src/part3_c_v3/refine.py',old)


def test_renamed_operator_is_numerically_identical_to_archived_final_operator():
    import importlib.util
    import importlib.machinery
    import sys
    import numpy as np
    from src.part3_c_v2.refine import refine,Parameters
    root=Path(__file__).resolve().parents[1]
    data=json.loads((root/'configs/provenance/c_revision.json').read_text())
    expected=next(g['src/part3_c_v3/refine.py'] for g in data['source_groups'] if 'src/part3_c_v3/refine.py' in g)
    path=root/data['snapshot_root']/expected
    assert h.digest(path)==expected
    loader=importlib.machinery.SourceFileLoader('_archived_c_final',str(path))
    spec=importlib.util.spec_from_loader(loader.name,loader);old=importlib.util.module_from_spec(spec)
    sys.modules[loader.name]=old;loader.exec_module(old)
    rng=np.random.default_rng(42);rgb=rng.integers(0,256,(45,61,3),dtype=np.uint8)
    z=np.exp(rng.normal(.6,.12,(45,61))).astype(np.float32)
    for method in ['C_v2','C_v2_no_RGB','C_v2_no_sharpen']:
        actual=refine(z,rgb,Parameters(gain=2.,max_log_change=.08),method=method)
        archived=old.refine(z,rgb,old.Parameters(gain=2.,max_log_change=.08),method=method.replace('C_v2','C_v3'))
        np.testing.assert_array_equal(actual,archived)
    del sys.modules[loader.name]
