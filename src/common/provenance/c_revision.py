"""C版本整理的显式路径/来源核验；不改写历史文件或伪造已删除输入。"""
from pathlib import Path
import hashlib
import json
from functools import lru_cache
from src.common.provenance import layout

ROOT=Path(__file__).resolve().parents[3]
MANIFEST=ROOT/'configs/provenance/c_revision.json'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=4)
def _settings(path,modified):return json.loads(Path(path).read_text())


def settings():return _settings(str(MANIFEST),MANIFEST.stat().st_mtime_ns)


def relative(path):
    p=Path(path)
    try:return str(p.relative_to(ROOT)) if p.is_absolute() else str(p)
    except ValueError:return None


def resolve(path):
    p=Path(path);name=relative(p)
    if name is None:return p
    for old,new in settings()['moves'].items():
        if name==old or name.startswith(old+'/'):
            value=Path(new+name[len(old):]);return ROOT/value if p.is_absolute() else value
    return layout.resolve_path(p)


def verify_identity(path,expected):
    """返回真实现存文件；若源码修订则查原字节快照及当前绑定，不返回假SHA。"""
    p=resolve(path);name=relative(path)
    if p.is_file() and digest(p)==expected:return p
    if settings()['retired_inputs'].get(name)==expected:
        raise FileNotFoundError('Authorized deleted input: '+name)
    if name is None or not name.startswith(('src/','pipelines/','configs/','scripts/')):
        raise ValueError('Retained input changed: '+str(path))
    snapshot=ROOT/settings()['snapshot_root']/expected
    if not snapshot.is_file() or snapshot.is_symlink() or digest(snapshot)!=expected:
        raise ValueError('Historical source snapshot differs: '+str(path))
    active_name=relative(p)
    # 旧算法仅存历史快照；同路径的新算法必须匹配另行登记的真实当前字节。
    if p.exists() and settings()['approved_current'].get(active_name)!=digest(p):
        raise ValueError('Current source binding differs: '+str(p))
    return p


def validate_sources(saved,archive_root=None):
    if saved not in settings()['source_groups']:
        if not all((ROOT/n).is_file() and digest(ROOT/n)==h for n,h in saved.items()):
            raise ValueError('Unknown source group')
    for name,expected in saved.items():
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe source path')
        verify_identity(ROOT/name,expected)
        if archive_root is not None:
            p=Path(archive_root)/name
            if p.is_symlink() or not p.is_file() or digest(p)!=expected:raise ValueError('Run snapshot changed')
    return dict(source_files=len(saved),scope='Original snapshot plus registered current binding')


def read_record(folder):return json.loads((resolve(folder)/'run_metadata.json').read_text())


def audit(folder,seen=None):
    folder=resolve(folder).resolve();seen=set() if seen is None else seen
    if folder in seen:return dict(scope='Already checked parent')
    seen.add(folder);record=read_record(folder)
    status=json.loads((folder/'status.json').read_text())
    if status.get('status') not in ('complete','subset_complete') or status['metadata_sha256']!=digest(folder/'run_metadata.json'):
        raise ValueError('History metadata/status differs')
    validate_sources(record['source_sha256'],folder/'provenance/source')
    actual={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}
    if actual!=set(record['artifacts'])|{'status.json','run_metadata.json'}:raise ValueError('History artifact coverage differs')
    for name,expected in record['artifacts'].items():
        if digest(folder/name)!=expected:raise ValueError('History artifact changed: '+name)
    deleted=[]
    for name,expected in record.get('input_files',record.get('input_sha256',{})).items():
        try:verify_identity(name,expected)
        except FileNotFoundError:deleted.append(name)
    for parent in record.get('parents',[]):
        name=relative(parent)
        if record.get('kind','').startswith('c_v3_') and any(name==p or name.startswith(p+'/') for p in settings()['retired_roots']):
            if name+'/run_metadata.json' not in settings()['retired_inputs']:raise ValueError('Unknown deleted parent')
            deleted.append(parent)
        else:
            parent_result=audit(parent,seen)
            deleted.extend(parent_result.get('authorized_deleted_dependencies',[]))
    return dict(passed=True,artifacts=len(record['artifacts']),source_files=len(record['source_sha256']),
                authorized_deleted_dependencies=deleted,complete_historical_replay_available=not deleted,
                scope='Retained artifact/source/input SHA; deleted dependencies checked against deletion receipts, not replayed')


def active_record(record):
    """只在内存提供新流程需要的同一参数/原始划分；历史八法不可冒充七法。"""
    data=json.loads(json.dumps(record))
    if not data.get('kind','').startswith('c_v3_'):return data
    data['historical_eight_method_run']=True
    data['kind']=data['kind'].replace('c_v3_','c_v2_',1)
    cfg=data['config'];cfg.pop('v2_root',None)
    cfg['protocol']='part3_c_local_compression_v2'
    cfg['methods']=[m.replace('C_v3','C_v2') for m in cfg['methods'] if m!='C_v2']
    cfg['output_root']='outputs/part3/direction_c_v2'
    data['parents']=[str(resolve(p)) for p in data.get('parents',[]) if not any(relative(p)==r or relative(p).startswith(r+'/') for r in settings()['retired_roots'])]
    return data
