"""校验方向重组前的真实源码快照；不修改旧路径、配置或运行记录。"""
from pathlib import Path, PurePosixPath
from src.common.provenance import layout
import hashlib
import json

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / 'configs/provenance/part3_frozen_sources.json'


def _manifest():
    return json.loads(MANIFEST.read_text())


def current_path(path):
    """仅解析已登记的配置/文件改名，不推测新路径。"""
    path = Path(path)
    if ROOT == layout.ROOT:
        path = layout.resolve_path(path)
    absolute = path.is_absolute()
    if absolute:
        try:
            relative = path.relative_to(ROOT).as_posix()
        except ValueError:
            return path
    else:
        relative = path.as_posix()
    value = Path(_manifest()['path_moves'].get(relative, relative))
    return ROOT / value if absolute else value


def canonical_config(value):
    """比较配置时仅容许登记的路径改名，所有参数/方法/数值保持严格一致。"""
    if ROOT == layout.ROOT:
        value = layout.normalize_outputs(value)
    if isinstance(value, dict):
        return {key: canonical_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [canonical_config(item) for item in value]
    if isinstance(value, str):
        moves = _manifest()['path_moves']
        if value in moves:
            return moves[value]
        path = Path(value)
        if path.is_absolute() and path.is_relative_to(ROOT):
            name = path.relative_to(ROOT).as_posix()
            if name in moves:
                return str(ROOT / moves[name])
    return value


def same_config(actual, expected):
    return canonical_config(actual) == canonical_config(expected)


def validate_sources(output, record, expected):
    """当前运行匹配当前源码；旧运行必须匹配固定清单及其真实逐文件快照。

    只检查源码身份，不代替输入/产物校验或数值重算，也不改写record。
    """
    saved = record['source_sha256']
    if ROOT == layout.ROOT:
        result = layout.validate_sources(saved, archive_root=Path(output)/'provenance/source')
        # Keep the B/C/v2 stage binding of the original frozen manifest.
        if saved != expected:
            kind = record.get('kind', '')
            group = 'v2' if kind.startswith('c_v2_') else ('comparison' if kind.startswith('study_') else 'base')
            if saved != _manifest()['groups'][group] and not any(saved == item['sources'] and kind == item['kind'] for item in _manifest().get('consolidation_source_groups', [])):
                raise ValueError('Wrong stage for registered historical sources')
        return result
    if saved == expected:
        mode = 'current_layout'
    else:
        kind = record.get('kind', '')
        group = 'v2' if kind.startswith('c_v2_') else (
            'comparison' if kind.startswith('study_') else 'base')
        if saved != _manifest()['groups'][group]:
            raise ValueError('Scientific source differs from current and registered historical sources')
        mode = 'archived_pre_direction_layout'
    output = Path(output).resolve()
    for name, digest in saved.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or '\\' in name:
            raise ValueError('Unsafe scientific source path')
        snapshot = output / 'provenance/source' / name
        if (not snapshot.is_file() or not snapshot.resolve().is_relative_to(output)
                or hashlib.sha256(snapshot.read_bytes()).hexdigest() != digest):
            raise ValueError('Archived scientific source changed: ' + name)
    if mode == 'archived_pre_direction_layout':
        moved = _manifest()['path_moves']
        # 数据/模型/公共指标等未参加重组的依赖仍必须匹配当前文件。
        for name, digest in saved.items():
            if name not in moved:
                path = ROOT / name
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError('Unmoved historical dependency changed: ' + name)
    return dict(mode=mode, source_files=len(saved), stored_record_unchanged=True)
