#!/usr/bin/env python3
"""生成全部654张测试图的背景虚化配置，不渲染、不执行模型或读取GT。"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import copy
import hashlib
import json
import sys
import h5py
import numpy as np
from scipy.io import loadmat
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pipelines.background_blur import run as app
from src.background_blur.render import focus_from_roi


def automatic_focus(depth, radius):
    """Fixed grid ROI depth 20th percentile; tie nearest image centre, then y/x."""
    height,width=depth.shape
    candidates=[]
    for y in range(64,height-64,32):
        for x in range(64,width-64,32):
            candidates.append((focus_from_roi(depth,[x,y],radius),x,y))
    if not candidates:raise ValueError('Image too small for fixed focus grid')
    target=float(np.percentile([r[0] for r in candidates],20))
    _,x,y=min(candidates,key=lambda r:(abs(r[0]-target),(r[1]-width/2)**2+(r[2]-height/2)**2,r[2],r[1]))
    return [x,y]


def zoom_around(xy, width=640, height=480):
    x,y=xy;x0=max(0,min(width-180,x-90));y0=max(0,min(height-180,y-90))
    return [x0,y0,x0+180,y0+180]


def prepare(output):
    output=Path(output).resolve();receipt=output.with_suffix('.provenance.json')
    if not output.is_relative_to(ROOT/'outputs/background_blur'):
        raise ValueError('Generated config must be under outputs/background_blur/')
    if output.exists() or receipt.exists():raise FileExistsError('Configuration/provenance already exists')
    cfg=app.configuration(ROOT/'configs/background_blur/static.yaml')
    reference=cfg['models'][cfg['reference_model']]
    parent=app.refined_folder(reference);record=app.read(parent/'run_metadata.json');status=app.read(parent/'status.json')
    if (status['status']!='complete' or not record['formal_complete'] or record['model']!=cfg['reference_model']
            or record['kind'] not in ('c_v3_evaluation','c_v2_evaluation') or app.sha(parent/'run_metadata.json')!=status['metadata_sha256']):
        raise ValueError('Correct complete reference evaluation required')
    score_path=parent/'per_image.csv'
    if app.sha(score_path)!=record['artifacts']['per_image.csv']:raise ValueError('Reference identities changed')
    import csv
    with score_path.open() as f:
        expected={r['sample_id']:r['source_prediction_sha256'] for r in csv.DictReader(f) if r['method']=='RAW'}
    indices=np.asarray(loadmat(ROOT/cfg['split'])['testNdxs']).reshape(-1)
    if len(indices)!=654 or len(set(indices.tolist()))!=654 or np.any(indices<=0):
        raise ValueError('Official 654 unique positive test indices required')
    digest=lambda rows:hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    manifest={'protocol':'background_blur_test654_preparation_v1',
        'command':sys.argv,'created_at_utc':datetime.now(timezone.utc).isoformat(),'GT_used':False,'models_executed':False,
        'selection':'Original four cases unchanged; other cases fixed 32px grid, 64px rim, 11x11 ROI median depth 20th percentile; centre/y/x tie',
        'source_sha256':{str(Path(__file__).resolve().relative_to(ROOT)):app.sha(__file__),**app.sources()},
        'input_sha256':{str(score_path):app.sha(score_path),str(parent/'run_metadata.json'):app.sha(parent/'run_metadata.json')}}
    for name in ['dataset','split']:
        path=(ROOT/cfg[name]).resolve();current=app.sha(path)
        if record['input_files'][str(path)]!=current:raise ValueError('Dataset/split identity differs')
        manifest['input_sha256'][str(path)]=current
    overrides={r['position']:copy.deepcopy(r) for r in cfg['cases']};rows=[]
    with h5py.File(ROOT/cfg['dataset'],'r') as f:
        for pos,index in enumerate(indices):
            index=int(index);key=f'test_{pos:04d}_mat_{index:04d}'
            scene=''.join(chr(int(v)) for v in np.asarray(f[f['scenes'][0,index-1]]).reshape(-1))
            path=ROOT/reference['native']/'predictions'/(key+'.npz');value=app.sha(path)
            if value!=expected[key]:raise ValueError('Reference RAW SHA differs: '+key)
            manifest['input_sha256'][str(path)]=value
            if pos in overrides:
                case=overrides[pos]
                if case['scene']!=scene:raise ValueError('Original scene identity changed')
            else:
                xy=automatic_focus(app.load_depth(path),cfg['focus_roi_radius'])
                case=dict(position=pos,scene=scene,focus_xy=xy,zoom=zoom_around(xy))
            rows.append(case)
            if pos%50==0:print(f'prepare: {pos+1}/654',flush=True)
    manifest['cases_sha256']=digest(rows);manifest['images']=len(rows)
    cfg['cases']=rows
    cfg['case_preparation']=dict(manifest=str(receipt.relative_to(ROOT)),
                                 manifest_sha256=hashlib.sha256((json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()).hexdigest(),
                                 cases_sha256=manifest['cases_sha256'])
    output.parent.mkdir(parents=True,exist_ok=True)
    with receipt.open('x') as f:f.write(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    with output.open('x') as f:yaml.safe_dump(cfg,f,allow_unicode=True,sort_keys=False)
    app.configuration(output)
    print('Configuration:',output)
    print('654 images / 1308 RAW-C comparisons / 2616 rendered images; rendering not started')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-config',type=Path,default=ROOT/'outputs/background_blur/configs/nyuv2_test654.yaml')
    prepare(parser.parse_args().output_config)
