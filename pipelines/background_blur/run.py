#!/usr/bin/env python3
"""独立背景虚化：只读已有RAW/C v2，渲染静态对照并重放核验。"""
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import asdict
import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
import time
import cv2
import h5py
import numpy as np
from PIL import Image
from scipy.io import loadmat
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common.provenance import c_revision
from src.background_blur.render import Settings, blur_background, focus_from_roi


def sha(path):
    h = hashlib.sha256()
    with c_revision.resolve(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):h.update(block)
    return h.hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def read(path):return json.loads(c_revision.resolve(path).read_text())

def refined_folder(setting):
    return c_revision.resolve(ROOT/setting.get('c_refined',setting.get('c_v3')))

def stored_method(folder):
    return 'C_v3' if read(folder/'run_metadata.json')['kind'].startswith('c_v3_') else 'C_v2'


def sources():
    paths = [ROOT/'src/background_blur/__init__.py', ROOT/'src/background_blur/render.py',
             Path(__file__).resolve(), ROOT/'scripts/background_blur/run.sh',
             ROOT/'configs/background_blur/static.yaml', ROOT/'src/common/provenance/c_revision.py', ROOT/'configs/provenance/c_revision.json']
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def configuration(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg['protocol'] != 'background_blur_static_v1' or cfg['reference_model'] not in cfg['models']:
        raise ValueError('Wrong application protocol/reference model')
    Settings(**cfg['renderer'])
    if not cfg['cases'] or len({r['position'] for r in cfg['cases']}) != len(cfg['cases']):
        raise ValueError('Distinct nonempty case positions required')
    for case in cfg['cases']:
        x0,y0,x1,y1 = case['zoom']
        if not 0 <= x0 < x1 <= 640 or not 0 <= y0 < y1 <= 480:
            raise ValueError('Invalid full-frame zoom')
    if not 0 < cfg['depth_display_m'][0] < cfg['depth_display_m'][1] or cfg['difference_amplification'] <= 0:
        raise ValueError('Invalid display settings')
    return cfg


def load_depth(path):
    with np.load(c_revision.resolve(path), allow_pickle=False) as data:z = data['depth_m'].copy()
    if z.shape != (480,640) or z.dtype != np.float32 or not np.isfinite(z).all() or (z <= 0).any():
        raise ValueError('Dense 480x640 positive float32 metric depth required')
    return z


def identities(cfg):
    indices = np.asarray(loadmat(ROOT/cfg['split'])['testNdxs']).reshape(-1)
    if len(indices) != 654 or len(set(indices.tolist())) != 654:
        raise ValueError('Official 654 test identities required')
    result=[]
    # Only images/scenes are accessed. No GT depth, labels or instances are read.
    with h5py.File(ROOT/cfg['dataset'], 'r') as f:
        for case in cfg['cases']:
            pos=case['position']
            if not isinstance(pos,int) or not 0 <= pos < len(indices):raise ValueError('Bad case position')
            index=int(indices[pos]);key=f'test_{pos:04d}_mat_{index:04d}'
            scene=''.join(chr(int(v)) for v in np.asarray(f[f['scenes'][0,index-1]]).reshape(-1))
            if scene != case['scene']:raise ValueError('Configured scene differs')
            rgb=np.asarray(f['images'][index-1]).transpose(2,1,0).copy()
            if rgb.shape != (480,640,3) or rgb.dtype != np.uint8:raise ValueError('Bad RGB')
            result.append((dict(case,sample_id=key,matlab_index=index),rgb))
    return result


def inputs(cfg, cases):
    result={}
    def bind(path, expected=None):
        path=c_revision.resolve(path).resolve()
        if expected is not None:c_revision.verify_identity(path,expected)
        digest=sha(path)
        result[str(path)]=digest
        return digest
    data_sha=bind(ROOT/cfg['dataset']);split_sha=bind(ROOT/cfg['split'])
    for model,setting in cfg['models'].items():
        folder=refined_folder(setting);record=read(folder/'run_metadata.json');status=read(folder/'status.json')
        bind(folder/'run_metadata.json',status['metadata_sha256'])
        if (status['status']!='complete' or not record['formal_complete'] or record['model']!=model
                or record['kind'] not in ('c_v3_evaluation','c_v2_evaluation') or record.get('limit') is not None):
            raise ValueError('Complete correct-model C v2 reference required')
        if record['input_files'][str((ROOT/cfg['dataset']).resolve())] != data_sha:
            raise ValueError('NYUv2 differs from original C v2 data')
        if record['input_files'][str((ROOT/cfg['split']).resolve())] != split_sha:
            raise ValueError('Split differs from C v2')
        c_revision.validate_sources(record['source_sha256'],folder/'provenance/source')
        for name,digest in record['source_sha256'].items():
            bind(folder/'provenance/source'/name,digest);bind(ROOT/name,digest)
        bind(folder/'per_image.csv',record['artifacts']['per_image.csv'])
        with (folder/'per_image.csv').open() as f:
            rows={(r['sample_id'],r['method']):r for r in csv.DictReader(f)}
        for case,_ in cases:
            key=case['sample_id'];raw=ROOT/setting['native']/'predictions'/(key+'.npz')
            bind(raw,rows[key,'RAW']['source_prediction_sha256'])
            if rows[key,stored_method(folder)]['source_prediction_sha256'] != result[str(raw.resolve())]:
                raise ValueError('RAW/C native source differs')
            name='predictions/'+stored_method(folder)+'/'+key+'.npz';bind(folder/name,record['artifacts'][name])
    return result


def save_image(path, rgb):
    path.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(rgb).save(path)


def pair_statistics(raw, refined, alpha_raw, alpha_c):
    difference=abs(refined.astype(float)-raw.astype(float))
    return dict(mean_absolute_render_change_0_255=float(difference.mean()),
                pixel_fraction_any_channel_change_at_least_1=float(np.mean(difference.max(axis=-1)>=1)),
                mean_absolute_alpha_change=float(np.mean(abs(alpha_c-alpha_raw))),
                raw_blur_alpha_mean=float(alpha_raw.mean()), c_v3_blur_alpha_mean=float(alpha_c.mean()),
                raw_strong_blur_fraction=float(np.mean(alpha_raw>.5)),
                c_v3_strong_blur_fraction=float(np.mean(alpha_c>.5)))


def figures(folder, case, rgb, depths, rendered, alphas, focus, cfg):
    x,y=case['focus_xy'];radius=cfg['focus_roi_radius'];lo,hi=cfg['depth_display_m']
    fig,ax=plt.subplots(2,3,figsize=(15,8))
    ax[0,0].imshow(rgb);ax[0,0].plot(x,y,'y+',ms=15,mew=2)
    ax[0,0].add_patch(plt.Rectangle((x-radius,y-radius),2*radius+1,2*radius+1,fill=False,color='yellow'))
    ax[0,0].set_title(f'RGB / shared focus {focus:.3f}m')
    for a,method in zip(ax[0,1:],['RAW','C_v3']):
        a.imshow(depths[method],cmap='turbo_r',vmin=lo,vmax=hi);a.set_title(f'{method} depth / {lo}-{hi} m (display clip)')
    ax[1,0].imshow(rgb);ax[1,0].set_title('Original RGB')
    for a,method in zip(ax[1,1:],['RAW','C_v3']):a.imshow(rendered[method]);a.set_title(method+' background blur')
    for a in ax.flat:a.axis('off')
    fig.suptitle(case['sample_id']+' / '+case['scene']);fig.tight_layout();fig.savefig(folder/'comparison.png',dpi=120);plt.close(fig)
    x0,y0,x1,y1=case['zoom'];roi=np.s_[y0:y1,x0:x1]
    fig,ax=plt.subplots(1,3,figsize=(12,4))
    for a,image,title in zip(ax,[rgb,rendered['RAW'],rendered['C_v3']],['RGB','RAW blur','C v2 blur']):
        a.imshow(image[roi],interpolation='nearest');a.set_title(title);a.axis('off')
    fig.suptitle(f'Fixed zoom x[{x0}:{x1}] y[{y0}:{y1}]');fig.tight_layout();fig.savefig(folder/'zoom.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for a,m in zip(ax[:2],['RAW','C_v3']):
        a.imshow(alphas[m],vmin=0,vmax=1,cmap='gray');a.set_title(m+' blur alpha [0,1]');a.axis('off')
    gain=cfg['difference_amplification']
    delta=np.clip(abs(rendered['RAW'].astype(float)-rendered['C_v3'].astype(float))*gain,0,255).astype(np.uint8)
    ax[2].imshow(delta);ax[2].set_title(f'Absolute RGB difference x{gain} (display only)');ax[2].axis('off')
    fig.tight_layout();fig.savefig(folder/'diagnostics.png',dpi=120);plt.close(fig)


def run(output, cfg):
    cases=identities(cfg);bound=inputs(cfg,cases)
    output.mkdir(parents=True,exist_ok=False)
    write(output/'status.json',dict(status='running'))
    start=time.perf_counter()
    record=dict(protocol=cfg['protocol'],config=cfg,input_sha256=bound,source_sha256=sources(),
                command=sys.argv,created_at_utc=datetime.now(timezone.utc).isoformat(),
                environment=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,
                                 opencv=cv2.__version__,h5py=h5py.__version__,opencv_threads=cv2.getNumThreads()),
                models_executed=False,training=False,GT_used_for_rendering=False,
                rendering='linear RGB / depth-controlled Gaussian levels / normalized background sources',
                reference_policy='Same Depth Pro RAW ROI median focus shared by both methods and both models',
                source_audit_scope='Selected prediction SHA, full C v2 source snapshots and direct data identity; no new full GT/operator audit')
    for name in record['source_sha256']:
        dest=output/'provenance/source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    try:
        rows=[];settings=Settings(**cfg['renderer'])
        for case,rgb in cases:
            key=case['sample_id']
            ref=ROOT/cfg['models'][cfg['reference_model']]['native']/'predictions'/(key+'.npz')
            focus=focus_from_roi(load_depth(ref),case['focus_xy'],cfg['focus_roi_radius'])
            save_image(output/key/'rgb.png',rgb)
            for model,setting in cfg['models'].items():
                folder=output/key/model;folder.mkdir(parents=True)
                depths={'RAW':load_depth(ROOT/setting['native']/'predictions'/(key+'.npz')),
                        'C_v3':load_depth(refined_folder(setting)/'predictions'/stored_method(refined_folder(setting))/(key+'.npz'))}
                rendered={};alphas={};times={}
                for method,z in depths.items():
                    t=time.perf_counter();rendered[method],alphas[method]=blur_background(rgb,z,focus,settings)
                    times[method]=time.perf_counter()-t
                    save_image(folder/(method+'_blur.png'),rendered[method])
                    save_image(folder/(method+'_alpha.png'),np.rint(alphas[method]*255).astype(np.uint8))
                np.savez_compressed(folder/'blur_weights.npz',**alphas)
                figures(folder,case,rgb,depths,rendered,alphas,focus,cfg)
                row=dict(sample_id=key,position=case['position'],matlab_index=case['matlab_index'],
                         scene=case['scene'],model=model,focus_xy=case['focus_xy'],focus_m=focus,
                         sharp_through_m=focus+settings.focus_margin_m,zoom=case['zoom'],
                         rgb_array_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                         renderer_seconds=times,**pair_statistics(rendered['RAW'],rendered['C_v3'],alphas['RAW'],alphas['C_v3']))
                rows.append(row)
                write(folder/'settings.json',dict(**row,renderer=asdict(settings)))
        write(output/'summary.json',dict(comparisons=rows,images=len(cases),models=list(cfg['models']),
              note='Image/alpha change measures difference, not improvement; no blur GT or accuracy claim.'))
        record['elapsed_seconds']=time.perf_counter()-start
        if record['source_sha256']!=sources():raise ValueError('Application source changed during run')
        for name,digest in bound.items():
            if sha(name)!=digest:raise ValueError('Input changed during rendering: '+name)
        record['artifacts']={str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name!='status.json'}
        write(output/'run_metadata.json',record)
        write(output/'status.json',dict(status='complete',metadata_sha256=sha(output/'run_metadata.json')))
    except BaseException as exc:
        write(output/'status.json',dict(status='failed',error=str(exc)));raise


def sealed(output):
    record=read(output/'run_metadata.json');status=read(output/'status.json')
    if status['status']!='complete' or sha(output/'run_metadata.json')!=status['metadata_sha256']:
        raise ValueError('Incomplete run or changed metadata')
    c_revision.validate_sources(record['source_sha256'],output/'provenance/source')
    actual={str(p.relative_to(output)) for p in output.rglob('*') if p.is_file()}
    if actual != set(record['artifacts'])|{'run_metadata.json','status.json'}:raise ValueError('Unexpected/missing artifact')
    for name,digest in record['artifacts'].items():
        if sha(output/name)!=digest:raise ValueError('Artifact changed: '+name)
    for name,digest in record['input_sha256'].items():
        c_revision.verify_identity(name,digest)
    return record


def verify(output):
    record=sealed(output);cfg=record['config'];cases=identities(cfg);rows=read(output/'summary.json')['comparisons']
    index={(r['sample_id'],r['model']):r for r in rows}
    if len(rows)!=len(cases)*len(cfg['models']) or len(index)!=len(rows):raise ValueError('Incomplete comparison rows')
    for case,rgb in cases:
        key=case['sample_id'];ref=ROOT/cfg['models'][cfg['reference_model']]['native']/'predictions'/(key+'.npz')
        focus=focus_from_roi(load_depth(ref),case['focus_xy'],cfg['focus_roi_radius'])
        for model,setting in cfg['models'].items():
            folder=output/key/model;row=index[key,model]
            if row['focus_m']!=focus:raise ValueError('RAW/C focus differs')
            for field in ['position','matlab_index','scene','focus_xy','zoom']:
                if row[field]!=case[field]:raise ValueError('Case identity/settings differ: '+field)
            if row['rgb_array_sha256']!=hashlib.sha256(rgb.tobytes()).hexdigest():
                raise ValueError('RGB identity differs')
            if read(folder/'settings.json')!=dict(**row,renderer=cfg['renderer']):
                raise ValueError('Saved per-case settings differ')
            images={};weights={}
            for method,source in [('RAW',ROOT/setting['native']/'predictions'/(key+'.npz')),
                                  ('C_v3',refined_folder(setting)/'predictions'/stored_method(refined_folder(setting))/(key+'.npz'))]:
                images[method],weights[method]=blur_background(rgb,load_depth(source),focus,Settings(**cfg['renderer']))
                actual=np.asarray(Image.open(folder/(method+'_blur.png')))
                if actual.shape!=images[method].shape or np.max(abs(actual.astype(float)-images[method]))>1:
                    raise ValueError('Rendered image replay differs')
                with np.load(folder/'blur_weights.npz',allow_pickle=False) as a:
                    np.testing.assert_allclose(a[method],weights[method],rtol=1e-6,atol=1e-8)
            for name,value in pair_statistics(images['RAW'],images['C_v3'],weights['RAW'],weights['C_v3']).items():
                if not np.isclose(row[name],value,rtol=1e-6,atol=1e-8):raise ValueError('Summary replay differs: '+name)
    return dict(passed=True,comparisons=len(rows),rendered_images_replayed=2*len(rows),
                shared_focus_replayed=True,weights_and_summary_replayed=True,
                run_metadata_sha256=sha(output/'run_metadata.json'),
                models_executed=False,GT_used_for_rendering=False,
                scope='Application images/weights/statistics and input/source/artifact SHA; no new depth evaluation or C operator replay')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['render','verify'])
    parser.add_argument('--config',type=Path,default=ROOT/'configs/background_blur/static.yaml')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args();cv2.setNumThreads(1)
    if args.action=='render':
        cfg=configuration(args.config);output=(args.output_dir or ROOT/cfg['output_root']/'static_v1').resolve()
        allowed=ROOT/'outputs/background_blur'
        if not output.is_relative_to(allowed):parser.error('Output must be under outputs/background_blur/')
        run(output,cfg)
    else:
        if not args.run:parser.error('--run required')
        result=verify(args.run.resolve())
        if args.report:
            if args.report.resolve().is_relative_to(args.run.resolve()):parser.error('Report must be outside sealed run')
            if args.report.exists():raise FileExistsError(args.report)
            write(args.report,result)
        print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
