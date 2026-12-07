"""目录迁移保持历史字节、来源绑定与严格拒绝篡改。"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from src.common.provenance import layout


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    old = 'src/metrics/example.py'
    new = 'src/common/metrics/example.py'
    original = b'def metric(x): return x.sum()\n'
    current = b'"""shared metric"""\ndef metric(x): return x.sum()\n'
    digest = hashlib.sha256(original).hexdigest()
    path = root / new
    path.parent.mkdir(parents=True)
    path.write_bytes(current)
    snapshot = root / 'audit/snapshots' / digest
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(original)
    data = dict(file_moves={old: new}, output_moves={'outputs/part1/clip': 'outputs/part1/part1B/clip'},
                groups={'legacy': {old: digest}}, individual={old: [digest]}, snapshot_root='audit/snapshots',
                approved_current={new: hashlib.sha256(current).hexdigest()})
    manifest = root / 'layout.json'
    manifest.write_text(json.dumps(data))
    monkeypatch.setattr(layout, 'ROOT', root)
    monkeypatch.setattr(layout, 'MANIFEST', manifest)
    return root, old, new, digest, snapshot


def test_legacy_output_resolves_without_old_directory_or_record_rewrite(project):
    root, _, _, _, _ = project
    original_path = root / 'outputs/part1/clip/run.json'
    current_path = root / 'outputs/part1/part1B/clip/run.json'
    current_path.parent.mkdir(parents=True)
    content = json.dumps({'parent': str(original_path), 'scientific_sources': {'src/metrics/example.py': 'sha'}})
    current_path.write_text(content)
    viewed = layout.read_json(original_path)
    assert viewed['parent'] == str(current_path)
    assert viewed['scientific_sources'] == {'src/metrics/example.py': 'sha'}
    assert current_path.read_text() == content
    assert not original_path.parent.exists()
    assert layout.resolve_path(root / 'outputs/part1/clip_other') == root / 'outputs/part1/clip_other'


def test_source_move_checks_both_original_and_active_source(project):
    root, old, new, digest, _ = project
    assert layout.verify_identity(root / old, digest) == root / new
    assert layout.sha(root / old) != digest  # Never return an old digest for changed bytes.
    assert layout.validate_sources({old: digest})['mode'] == 'registered_historical_layout'
    (root / new).write_text('def metric(x): return 0\n')
    with pytest.raises(ValueError, match='registered layout'):
        layout.validate_sources({old: digest})


def test_old_snapshot_cannot_be_substituted(project):
    _, old, _, digest, snapshot = project
    snapshot.write_bytes(b'changed')
    with pytest.raises(ValueError, match='snapshot changed'):
        layout.validate_sources({old: digest})


def test_unknown_source_group_is_not_accepted_file_by_file(project):
    _, old, _, digest, _ = project
    with pytest.raises(ValueError, match='registered historical'):
        layout.validate_sources({old: digest, 'src/unknown.py': digest})


def test_archived_run_snapshot_still_requires_real_bytes(project):
    root, old, _, digest, snapshot = project
    archive = root / 'outputs/run/provenance/source'
    target = archive / old
    target.parent.mkdir(parents=True)
    target.write_bytes(snapshot.read_bytes())
    assert layout.validate_sources({old: digest}, archive_root=archive)['source_files'] == 1
    target.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Archived scientific source changed'):
        layout.validate_sources({old: digest}, archive_root=archive)


def test_prediction_digest_does_not_use_source_compatibility(project):
    root, _, _, digest, _ = project
    prediction = root / 'outputs/part1/part1B/clip/raw.npy'
    prediction.parent.mkdir(parents=True)
    prediction.write_bytes(b'wrong array')
    with pytest.raises(ValueError, match='SHA256 changed'):
        layout.verify_identity(root / 'outputs/part1/clip/raw.npy', digest)


def test_normalization_preserves_nonpath_values_and_original_dict(project):
    data = {'output': 'outputs/part1/clip/run', 'description': 'See outputs/part1/clip/run',
            'url': 'https://example.com/outputs/part1/clip/run', 'parameters': [0.1, 2, None]}
    before = deepcopy(data)
    result = layout.normalize_outputs(data)
    assert data == before
    assert result['output'] == 'outputs/part1/part1B/clip/run'
    for name in ('description', 'url', 'parameters'):
        assert result[name] == before[name]


def test_part_outputs_are_task_directories_with_no_legacy_aliases():
    if not (layout.ROOT / 'outputs/part1/part1A').exists():
        pytest.skip('公开源码包不包含outputs')
    for old, new in layout.manifest()['output_moves'].items():
        # 路径登记保留历史解析；用户清空的待重跑任务不要求已有产物。
        if new != 'outputs/part3/direction_c_v2':
            assert (layout.ROOT / new).is_dir()
        assert not (layout.ROOT / old).exists()
        assert not (layout.ROOT / new).is_symlink()
