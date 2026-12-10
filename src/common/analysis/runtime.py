"""只读分析的输入、配对统计、封存和来源核验。"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import sys
import shutil
import importlib.metadata
import numpy as np
import pandas as pd
from src.common.provenance import c_revision
ROOT = Path(__file__).resolve().parents[3]
MODELS = ('depth_pro', 'unidepth_v2')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


class Inputs:
    def __init__(self):
        self.files = {}

    def track(self, path):
        path = c_revision.resolve(path).resolve()
        self.files[str(path.relative_to(ROOT))] = sha(path)
        return path

    def sealed(self, run, name):
        run = c_revision.resolve(run)
        meta = self.track(run/'run_metadata.json')
        record = json.loads(meta.read_text())
        status = json.loads(self.track(run/'status.json').read_text())
        if status.get('status') != 'complete' or status.get('metadata_sha256') != sha(meta):
            raise ValueError('Incomplete or unbound parent: '+str(run))
        p = self.track(run/name)
        if record['artifacts'].get(name) != sha(p):
            raise ValueError('Parent artifact SHA differs: '+str(p))
        return p


def paired(rows, methods, expected=None):
    if rows.duplicated(['sample_id', 'method']).any():
        raise ValueError('Duplicate image/method')
    ids = None
    for method in methods:
        group = rows[rows.method == method]
        if expected is not None and len(group) != expected:
            raise ValueError('Incomplete method coverage: '+method)
        current = set(group.sample_id)
        if ids is not None and ids != current:
            raise ValueError('Methods have different image identities')
        ids = current
    scenes = rows.groupby('sample_id').scene.nunique()
    if (scenes != 1).any():
        raise ValueError('Scene identities differ across methods')


def change_counts(values, eps=1e-12):
    v = np.asarray(values, float)
    return dict(improved=int((v < -eps).sum()), worsened=int((v > eps).sum()),
                unchanged=int((abs(v) <= eps).sum()))


def quantiles(values):
    v = np.asarray(values, float)
    return dict(zip(('q05', 'q25', 'median', 'q75', 'q95'), map(float, np.quantile(v, [.05,.25,.5,.75,.95]))))


def plot_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def verify_run(output, task, model):
    output=Path(output)
    status=json.loads((output/'status.json').read_text())
    if status.get('status')!='complete' or status.get('metadata_sha256')!=sha(output/'run_metadata.json'):
        raise ValueError('Analysis metadata/status differs')
    record=json.loads((output/'run_metadata.json').read_text())
    if record['task']!=task or record['model']!=model:
        raise ValueError('Analysis identity differs')
    actual={str(p.relative_to(output)) for p in output.rglob('*') if p.is_file() and p.name not in ('run_metadata.json','status.json')}
    if actual!=set(record['artifacts']):raise ValueError('Analysis artifact coverage differs')
    for name,digest in record['artifacts'].items():
        if sha(output/name)!=digest:raise ValueError('Analysis artifact differs: '+name)
    for name,digest in record['input_sha256'].items():
        c_revision.verify_identity(ROOT/name,digest)
    for name,digest in record['source_sha256'].items():
        if sha(output/'provenance/source'/name)!=digest:raise ValueError('Source snapshot differs')
        c_revision.verify_identity(ROOT/name,digest)
    return dict(passed=True,scope='SHA/coverage/source/identity only; no numeric replay',
                artifacts=len(actual),inputs=len(record['input_sha256']))


def run_cli(direction, actions, default, sources):
    parser=argparse.ArgumentParser(description='读取已封存表格作分析或核验，不重新预测或选参')
    parser.add_argument('task',choices=list(actions),nargs='?',default=default)
    parser.add_argument('--model',choices=MODELS,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--verify',action='store_true',help='只校验既有分析SHA/来源/身份，不作全量数值重放')
    args=parser.parse_args(); output=args.output_dir.resolve()
    task,function=actions[args.task]
    expected=ROOT/'outputs/part3'/direction/args.model
    if not output.is_relative_to(expected) or output==expected:raise ValueError('Use a new analysis subdirectory of the corresponding model output')
    if args.verify:
        print(json.dumps(verify_run(output,task,args.model),ensure_ascii=False));return
    output.mkdir(parents=True,exist_ok=False);dump(output/'status.json',dict(status='running'))
    inputs=Inputs();result=function(args.model,output,inputs);dump(output/'summary.json',result)
    tracked=[Path(__file__), *[ROOT/name for name in sources], ROOT/'src/common/data/nyuv2.py', ROOT/'src/common/metrics/scale_boundary.py', ROOT/'src/common/provenance/c_revision.py', ROOT/'configs/provenance/c_revision.json']
    for path in tracked:
        dest=output/'provenance/source'/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    record=dict(protocol='bc_readonly_analysis_v1',command=sys.argv,created_at_utc=datetime.now(timezone.utc).isoformat(),
        task=task,model=args.model,python=sys.version,
        packages={p:importlib.metadata.version(p) for p in ('numpy','pandas','matplotlib','h5py','scipy')},input_sha256=inputs.files,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in tracked},
        no_parameter_selection=True,no_predictions_modified=True,formal_evaluation_replayed=False,
        artifacts={str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.is_file() and p.name!='status.json'})
    dump(output/'run_metadata.json',record);dump(output/'status.json',dict(status='complete',metadata_sha256=sha(output/'run_metadata.json')))
    print(json.dumps(dict(output=str(output),status='complete'),ensure_ascii=False))
