"""C v2：开发候选权衡、剖面覆盖/消融关联和局部案例诊断。"""
import json
from collections import Counter
import numpy as np
import pandas as pd
from src.common.analysis.runtime import ROOT, sha, dump, paired, plot_setup
METHODS = ('RAW', 'C_v2', 'C_v2_no_sharpen', 'C_v2_no_RGB')

def read_table(path):
    frame=pd.read_csv(path)
    if 'method' in frame and frame.method.str.contains('C_v3',regex=False).any():
        frame=frame[frame.method!='C_v2'].copy()
        frame['method']=frame.method.str.replace('C_v3','C_v2',regex=False)
    return frame


def common_width(profiles, methods):
    if profiles.duplicated(['sample_id','profile_id','method']).any():
        raise ValueError('Duplicate profile identity')
    status = profiles.pivot(index=['sample_id','profile_id'], columns='method', values='status')
    if set(methods)-set(status.columns):
        raise ValueError('Missing profile method')
    shared = status.index[(status[list(methods)] == 'measurable').all(axis=1)]
    result = {}
    for method in methods:
        p = profiles[profiles.method == method].set_index(['sample_id','profile_id']).loc[shared]
        result[method] = float(p.groupby(level='sample_id').width_10_90_px.mean().mean()) if len(p) else None
    return result, len(shared)


def transitions(profiles):
    if profiles.duplicated(['sample_id','profile_id','method']).any():
        raise ValueError('Duplicate profile identity')
    p = profiles.pivot(index=['sample_id','profile_id'], columns='method', values='status')
    if set(METHODS)-set(p.columns) or p[list(METHODS)].isna().any().any():
        raise ValueError('Profile coverage differs')
    counts = p.groupby(['RAW','C_v2']).size().rename('count').reset_index()
    lost = p[(p.RAW == 'measurable') & (p.C_v2 != 'measurable')].copy()
    def category(row):
        no_rgb = row.C_v2_no_RGB == 'measurable'
        no_sharpen = row.C_v2_no_sharpen == 'measurable'
        if no_rgb and no_sharpen:return 'both_ablations_measurable'
        if no_rgb:return 'only_no_RGB_measurable'
        if no_sharpen:return 'only_no_sharpen_measurable'
        return 'neither_ablation_measurable'
    lost['association'] = [category(row) for row in lost.itertuples()]
    return counts, lost.reset_index()


def analyze_c(model, output, inputs):
    base=ROOT/'outputs/part3/direction_c_v2'/model
    development=base/'development_v1';evaluation=base/'evaluation_v1'
    cfg=json.loads(inputs.sealed(evaluation,'summary.json').read_text())
    selection=json.loads(inputs.sealed(development,'selection_before_validation.json').read_text())
    candidates=[r['candidate'] for r in selection['ranking']]
    tune=read_table(inputs.sealed(development,'tune/per_image.csv'))
    profiles=read_table(inputs.sealed(development,'tune/profiles.csv'))
    paired(tune,['RAW',*candidates],636)
    widths,common=common_width(profiles,['RAW',*candidates])
    candidate_rows=[]
    for method in ['RAW',*candidates]:
        t=tune[tune.method==method];p=profiles[profiles.method==method]
        candidate_rows.append(dict(method=method,selected=method==selection['selected'],images=len(t),
          si=float(t.si_boundary_f1.mean()),abs_rel=float(t.abs_rel.mean()),
          texture_fraction=float(t.texture_spurious_fraction.mean()),width_common_px=widths[method],
          common_profiles=common,measurable=int((p.status=='measurable').sum()),
          ambiguous=int((p.status=='ambiguous_crossings').sum()),
          weak=int((p.status=='weak_contrast').sum())))
    pd.DataFrame(candidate_rows).to_csv(output/'tune_candidates.csv',index=False)
    formal=read_table(inputs.sealed(evaluation,'profiles.csv'))
    counts,lost=transitions(formal)
    counts.to_csv(output/'profile_transitions.csv',index=False);lost.to_csv(output/'lost_profiles.csv',index=False)
    # 两个消融均为相同冻结参数：这是配对关联诊断，不是各组件的独立最优结果。
    associations=dict(Counter(lost.association))
    lost_per_scene=lost.merge(formal[formal.method=='RAW'][['sample_id','profile_id','scene']],on=['sample_id','profile_id'],validate='one_to_one')
    lost_per_scene.groupby('scene').size().rename('lost_profiles').sort_values(ascending=False).to_csv(output/'lost_profiles_per_scene.csv')
    data=pd.DataFrame(candidate_rows);plt=plot_setup();fig,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].scatter(data.width_common_px,data.si,c=np.arange(len(data)),cmap='viridis')
    for row in candidate_rows:ax[0].annotate(row['method'],(row['width_common_px'],row['si']),fontsize=6)
    ax[0].set(xlabel='Tune common-support width (px), lower is sharper',ylabel='Tune SI F1')
    ax[1].bar(data.method,data.ambiguous);ax[1].tick_params(axis='x',labelrotation=65,labelsize=7);ax[1].set(ylabel='Ambiguous profiles on the fixed tune profiles')
    fig.tight_layout();fig.savefig(output/'candidate_tradeoffs.png',dpi=150);plt.close(fig)
    return dict(model=model,selected_unchanged=selection['selected'],candidates=candidate_rows,
                raw_profiles=int((formal.method=='RAW').sum()),lost_from_raw_measurable=len(lost),
                associations=associations,transitions=counts.to_dict('records'),
                interpretation='Ablation association only; no exclusive causal attribution. Common widths use RAW plus all SIX candidates, image weighted, not the six formal methods.',
                cases_command='Run analyze.py cases for deterministic post-hoc images of each loss association and a measurable control.')


def analyze_cases(model, output, inputs):
    from src.common.data.nyuv2 import NYUv2LabeledDataset
    from src.common.metrics.scale_boundary import extract_profile, profile_shape
    import yaml
    base=ROOT/'outputs/part3/direction_c_v2'/model/'evaluation_v1'
    formal=read_table(inputs.sealed(base,'profiles.csv'));_,lost=transitions(formal)
    scores=read_table(inputs.sealed(base,'per_image.csv'))
    selected=[]
    for name, group in lost.groupby('association',sort=True):
        row=group.sort_values(['sample_id','profile_id']).iloc[0]
        selected.append((name,row.sample_id,int(row.profile_id)))
    wide=formal.pivot(index=['sample_id','profile_id'],columns='method',values='status')
    control=wide.index[(wide[list(METHODS)]=='measurable').all(axis=1)]
    if len(control):selected.append(('measurable_control',control[0][0],int(control[0][1])))
    source=ROOT/'outputs/part2/part2A'/('depth_pro_nyuv2' if model=='depth_pro' else 'unidepth_v2_nyuv2')/'frozen_v1'
    # 资源SHA须与既有正式运行输入绑定一致；不读取GT来改变预测或选参。
    meta=json.loads((base/'run_metadata.json').read_text())
    dataset_path=ROOT/'data/nyuv2/nyu_depth_v2_labeled.mat';split_path=ROOT/'data/nyuv2/splits.mat'
    for path in [dataset_path,split_path]:
        digest=sha(inputs.track(path));expected=meta['input_files'].get(str(path))
        if expected != digest:raise ValueError('Dataset/split not bound to formal input: '+str(path))
    source_path=ROOT/'src/common/metrics/scale_boundary.py';inputs.track(source_path)
    if sha(source_path)!=meta['source_sha256']['src/common/metrics/scale_boundary.py']:raise ValueError('Profile source differs')
    plt=plot_setup();allrows=[]
    with NYUv2LabeledDataset(dataset_path,split_path) as ds:
        for category,key,number in selected:
            target_rows=formal[(formal.sample_id==key)&(formal.profile_id==number)].set_index('method')
            profile=target_rows.loc['RAW'].to_dict()
            for k in ['x','y','radius_px']:profile[k]=int(profile[k])
            sample=ds.get_test_sample(int(key.split('_')[1]));assert sample.matlab_index_1based==int(key.split('_')[-1])
            arrays={'GT':sample.depth_m};data={}
            for method in METHODS:
                path=source/'predictions'/(key+'.npz') if method=='RAW' else base/'predictions'/(method.replace('C_v2','C_v3') if meta['kind'].startswith('c_v3_') else method)/(key+'.npz')
                if method=='RAW':
                    inputs.track(path);expected=scores[(scores.sample_id==key)&(scores.method=='RAW')].source_prediction_sha256.iloc[0]
                    if sha(path)!=expected:raise ValueError('RAW source differs')
                else:inputs.sealed(base,str(path.relative_to(base)))
                with np.load(path,allow_pickle=False) as z:arrays[method]=z['depth_m'].copy()
            fig,ax=plt.subplots(1,3,figsize=(15,4));ax[0].imshow(sample.rgb)
            x,y=profile['x']+41,profile['y']+45;r=profile['radius_px']
            if profile['axis']=='x':ax[0].plot([x-r,x+r],[y,y],'r-')
            else:ax[0].plot([x,x],[y-r,y+r],'r-')
            ax[0].set_title(key+' / '+category,fontsize=8);ax[0].axis('off')
            for method,z in arrays.items():
                v=extract_profile(z[45:471,41:601],profile);data[method]=v.tolist()
                s=profile_shape(v,5,1.10 if method=='GT' else 1.05)
                ax[1].plot(v,label=method,lw=1)
                if s['log_contrast']>=np.log(1.10 if method=='GT' else 1.05):
                    ax[2].plot((v-s['left_m'])/(s['right_m']-s['left_m']),label=method,lw=1)
                if method!='GT':
                    original=target_rows.loc[method]
                    if s['status']!=original.status or s['crossing_50_count']!=int(original.crossing_50_count):raise ValueError('Case status replay differs')
            for level in [.1,.5,.9]:ax[2].axhline(level,lw=.5,color='gray',ls='--')
            ax[1].set(xlabel='Profile sample index',ylabel='Depth (m)');ax[1].legend(fontsize=6)
            ax[2].set(xlabel='Profile sample index',ylabel='Own-plateau normalized shape (not metric alignment)');ax[2].legend(fontsize=6)
            fig.tight_layout();name=key+f'_profile{number}';fig.savefig(output/(name+'.png'),dpi=140);plt.close(fig)
            row=dict(category=category,sample_id=key,profile_id=number,scene=sample.scene,
                     coordinate_system='profiles.csv uses crop-local coordinates; full RGB adds x=41,y=45',
                     profile=profile,status={m:target_rows.loc[m].status for m in METHODS},values_m=data,
                     image=name+'.png',selection='lexicographically first in each ablation-loss group; post-hoc, not representative prevalence')
            dump(output/(name+'.json'),row);allrows.append({k:row[k] for k in ['category','sample_id','profile_id','scene','status','image']})
    return dict(model=model,cases=allrows,scope='Selected cases only; status/crossing replay from existing arrays. No new C inference or component causal proof.')
