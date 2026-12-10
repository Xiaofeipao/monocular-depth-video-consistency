"""公共只读分析的配对与来源保护。"""
import pandas as pd
import pytest
from src.common.analysis import runtime as a


def test_pairing_rejects_missing_and_duplicate():
    rows=pd.DataFrame([dict(sample_id='a',method='RAW',scene='s'),dict(sample_id='a',method='C',scene='s')])
    a.paired(rows,['RAW','C'],1)
    with pytest.raises(ValueError):a.paired(rows.iloc[:1],['RAW','C'],1)
    with pytest.raises(ValueError):a.paired(pd.concat([rows,rows]),['RAW','C'])


def test_improvement_sign_and_zero_tolerance():
    assert a.change_counts([-.1,.2,0,1e-14])==dict(improved=1,worsened=1,unchanged=2)


def test_verification_rejects_artifact_input_and_identity(tmp_path,monkeypatch):
    monkeypatch.setattr(a,'ROOT',tmp_path)
    monkeypatch.setattr(a.c_revision,'ROOT',tmp_path)
    monkeypatch.setattr(a.c_revision,'verify_identity',lambda p,h: p if a.sha(p)==h else (_ for _ in ()).throw(ValueError('Analysis input differs')))
    source=tmp_path/'source.py';source.write_text('original')
    inp=tmp_path/'input.csv';inp.write_text('original input')
    run=tmp_path/'run';run.mkdir();artifact=run/'summary.json';artifact.write_text('{}')
    snapshot=run/'provenance/source/source.py';snapshot.parent.mkdir(parents=True);snapshot.write_bytes(source.read_bytes())
    record=dict(task='b',model='depth_pro',input_sha256={'input.csv':a.sha(inp)},
                source_sha256={'source.py':a.sha(source)},artifacts={'summary.json':a.sha(artifact),'provenance/source/source.py':a.sha(snapshot)})
    a.dump(run/'run_metadata.json',record);a.dump(run/'status.json',dict(status='complete',metadata_sha256=a.sha(run/'run_metadata.json')))
    assert a.verify_run(run,'b','depth_pro')['passed']
    with pytest.raises(ValueError,match='identity'):a.verify_run(run,'b','unidepth_v2')
    artifact.write_text('{"wrong":true}')
    with pytest.raises(ValueError,match='artifact differs'):a.verify_run(run,'b','depth_pro')
    artifact.write_text('{}');inp.write_text('changed')
    with pytest.raises(ValueError,match='input differs'):a.verify_run(run,'b','depth_pro')
