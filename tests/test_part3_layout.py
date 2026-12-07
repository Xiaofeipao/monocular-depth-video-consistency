"""方向目录重组：保留历史身份，拒绝篡改/未知来源与参数变化。"""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import pytest
from src.common.provenance import refinement_history as history


@pytest.fixture
def old_run(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    name = 'src/refinement/formula.py'
    data = b'def formula(x): return x * 2\n'
    digest = hashlib.sha256(data).hexdigest()
    manifest = root / 'sources.json'
    root.mkdir()
    manifest.write_text(json.dumps(dict(groups=dict(base={name: digest}, comparison={}, v2={}),
        path_moves={name: 'src/part3_c/formula.py',
                    'configs/part3/direction_c.yaml': 'configs/part3_c/refinement.yaml'})))
    monkeypatch.setattr(history, 'ROOT', root)
    monkeypatch.setattr(history, 'MANIFEST', manifest)
    run = root / 'outputs/run'
    snapshot = run / 'provenance/source' / name
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(data)
    record = dict(kind='c_evaluation', source_sha256={name: digest})
    return root, run, snapshot, record


def test_historical_snapshot_is_checked_without_rewriting_identity(old_run):
    root, run, _, record = old_run
    saved = deepcopy(record)
    result = history.validate_sources(run, record, {'src/part3_c/formula.py': 'new'})
    assert result['mode'] == 'archived_pre_direction_layout'
    assert record == saved
    assert not (root / 'src/refinement').exists()


def test_snapshot_tampering_cannot_be_hidden_by_repacking_metadata(old_run):
    _, run, snapshot, record = old_run
    snapshot.write_bytes(b'def formula(x): return x * 99\n')
    with pytest.raises(ValueError, match='snapshot|source changed'):
        history.validate_sources(run, record, {})
    record['source_sha256'][next(iter(record['source_sha256']))] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='registered historical'):
        history.validate_sources(run, record, {})


def test_wrong_historical_stage_is_rejected(old_run):
    _, run, _, record = old_run
    record['kind'] = 'c_v2_evaluation'
    with pytest.raises(ValueError, match='registered historical'):
        history.validate_sources(run, record, {})


def test_current_source_snapshot_also_requires_real_bytes(old_run):
    _, run, snapshot, record = old_run
    expected = dict(record['source_sha256'])
    assert history.validate_sources(run, record, expected)['mode'] == 'current_layout'
    snapshot.unlink()
    with pytest.raises(ValueError, match='source changed'):
        history.validate_sources(run, record, expected)


def test_only_registered_path_changes_are_configuration_equivalent(old_run):
    root, _, _, _ = old_run
    old = dict(base_config='configs/part3/direction_c.yaml', parameters={'radius': 2},
               url='https://example.invalid/file', methods=['RAW', 'C'])
    new = deepcopy(old)
    new['base_config'] = 'configs/part3_c/refinement.yaml'
    assert history.same_config(old, new)
    assert history.current_path(root / old['base_config']) == root / new['base_config']
    for key, value in [('parameters', {'radius': 3}), ('methods', ['C', 'RAW']),
                       ('url', 'https:/example.invalid/file')]:
        changed = deepcopy(new)
        changed[key] = value
        assert not history.same_config(old, changed)


def test_unmoved_shared_dependency_still_must_match(old_run):
    root, run, _, record = old_run
    name = next(iter(record['source_sha256']))
    settings = json.loads(history.MANIFEST.read_text())
    del settings['path_moves'][name]
    history.MANIFEST.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match='Unmoved historical'):
        history.validate_sources(run, record, {})


def test_symlink_cannot_replace_snapshot_with_external_file(old_run, tmp_path):
    _, run, snapshot, record = old_run
    outside = tmp_path / 'external.py'
    outside.write_bytes(snapshot.read_bytes())
    snapshot.unlink()
    snapshot.symlink_to(outside)
    with pytest.raises(ValueError, match='source changed'):
        history.validate_sources(run, record, {})
