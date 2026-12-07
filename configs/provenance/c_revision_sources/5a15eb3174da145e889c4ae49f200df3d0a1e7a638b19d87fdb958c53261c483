"""解析已登记的项目搬迁；文件摘要始终来自真实字节，旧记录只读。"""
from __future__ import annotations

import base64
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / 'configs/provenance/project_layout.json'


@lru_cache(maxsize=4)
def _load_manifest(name, modified):
    return json.loads(Path(name).read_text())


def manifest():
    return _load_manifest(str(MANIFEST), MANIFEST.stat().st_mtime_ns)


def _relative(path):
    value = Path(path).expanduser()
    if value.is_absolute():
        try:
            return value.relative_to(ROOT).as_posix(), True
        except ValueError:
            return None, True
    return value.as_posix(), False


def _output_name(name):
    for old, new in manifest()['output_moves'].items():
        if name == old or name.startswith(old + '/'):
            return new + name[len(old):]
    return name


def resolve_path(path):
    """只解析清单内的项目路径；不为旧目录创建别名或链接。"""
    name, absolute = _relative(path)
    if name is None:
        return Path(path).expanduser()
    previous = ROOT / 'configs/provenance/part3_frozen_sources.json'
    moves = _load_manifest(str(previous), previous.stat().st_mtime_ns)['path_moves'] if previous.exists() else {}
    name = moves.get(name, name)
    name = manifest()['file_moves'].get(name, name)
    value = Path(_output_name(name))
    return ROOT / value if absolute else value


def normalize_outputs(value):
    """仅在内存中解析结果路径；源码清单的原路径和摘要保持原样。"""
    if isinstance(value, dict):
        return {normalize_outputs(k): normalize_outputs(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize_outputs(v) for v in value]
    if isinstance(value, str):
        name, absolute = _relative(value)
        if name is not None:
            mapped = _output_name(name)
            if mapped != name:
                return str(ROOT / mapped) if absolute else mapped
    return value


def read_json(path):
    return normalize_outputs(json.loads(resolve_path(path).read_text()))


def sha(path):
    h = hashlib.sha256()
    with resolve_path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def _safe_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name:
        raise ValueError('Unsafe scientific source path: ' + name)


def _active_source(name, historical_digest=None):
    path = resolve_path(ROOT / name)
    key = path.relative_to(ROOT).as_posix()
    if historical_digest is not None and path.is_file() and sha(path) == historical_digest:
        return
    expected = manifest()['approved_current'].get(key)
    if expected is None or not path.is_file() or sha(path) != expected:
        raise ValueError('Current source/config differs from registered layout: ' + key)


def _snapshot(name, digest):
    _safe_name(name)
    if digest not in manifest()['individual'].get(name, []):
        raise ValueError('Unknown historical source/config: ' + name)
    path = ROOT / manifest()['snapshot_root'] / digest
    if not path.is_file() or path.is_symlink() or sha(path) != digest:
        raise ValueError('Historical source snapshot changed: ' + name)


def verify_identity(path, digest):
    """数据/产物严格核对原摘要；源码/配置改名另查原快照与当前绑定。"""
    resolved = resolve_path(path)
    if resolved.is_file() and sha(resolved) == digest:
        return resolved
    name, _ = _relative(path)
    if name is None or not name.startswith(('src/', 'pipelines/', 'scripts/', 'configs/')):
        raise ValueError('File SHA256 changed: ' + str(path))
    _snapshot(name, digest)
    _active_source(name, digest)
    return resolved


def validate_sources(saved, *, archive_root=None, embedded=None):
    """当前逐文件验证；历史来源须匹配完整来源组，并核验真实归档。"""
    registered = saved in manifest()['groups'].values()
    for name, digest in saved.items():
        _safe_name(name)
        if registered:
            _snapshot(name, digest)
            resolved = resolve_path(ROOT / name)
            # 已删除的历史模块只保留真实快照；仍在使用的依赖检查当前绑定。
            if resolved.is_file() or name in manifest()['file_moves']:
                _active_source(name, digest)
        elif not (ROOT / name).is_file() or sha(ROOT / name) != digest:
            raise ValueError('Scientific source differs from current and registered historical sources: ' + name)
        if archive_root is not None:
            root = Path(archive_root).resolve()
            snapshot = root / name
            if (not snapshot.is_file() or snapshot.is_symlink()
                    or not snapshot.resolve().is_relative_to(root)
                    or hashlib.sha256(snapshot.read_bytes()).hexdigest() != digest):
                raise ValueError('Archived scientific source changed: ' + name)
        if embedded is not None:
            try:
                content = base64.b64decode(embedded[name], validate=True)
            except (KeyError, ValueError) as exc:
                raise ValueError('Invalid embedded source: ' + name) from exc
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError('Embedded scientific source changed: ' + name)
    return {'mode': 'registered_historical_layout' if registered else 'current_layout',
            'source_files': len(saved), 'stored_record_unchanged': True}
