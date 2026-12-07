"""B：冻结尺度的逐图、场景、偏差分组与泛化诊断。"""
import json
import numpy as np
import pandas as pd
from src.common.analysis.runtime import ROOT, sha, paired, change_counts, quantiles, plot_setup

def read_table(path):
    return pd.read_csv(path)

def analyze_b(model, output, inputs):
    base = ROOT/'outputs/part3/direction_b'/model
    fit, evaluation = base/'estimators_fit_v1', base/'estimators_evaluation_v1'
    rows = read_table(inputs.sealed(evaluation,'per_image.csv'))
    scales = json.loads(inputs.sealed(fit,'frozen_scales.json').read_text())['scales']
    paired(rows, ['RAW',*scales], 654)
    dev = read_table(inputs.sealed(fit,'development_statistics.csv'))
    if len(dev) != 795 or dev.sample_id.nunique() != 795:raise ValueError('Wrong development coverage')
    # 2A表只作为既有尺度诊断；其manifest是历史封存依据，不宣称重算像素。
    extra_root = ROOT/'outputs/part2/part2A/scale_boundary_v1'
    manifest = json.loads(inputs.track(extra_root/'manifest.json').read_text())
    extra_path = inputs.track(extra_root/'tables/per_image.csv')
    if manifest['tables/per_image.csv'] != sha(extra_path):raise ValueError('2A table SHA differs')
    extra = read_table(extra_path);extra = extra[extra.model == model].set_index('sample_id')
    raw = rows[rows.method == 'RAW'].set_index('sample_id').sort_index()
    if set(raw.index) != set(extra.index):raise ValueError('2A/B sample coverage differs')
    extra = extra.loc[raw.index]
    if not np.allclose(extra.primary_abs_rel,raw.abs_rel,rtol=1e-9,atol=1e-12):raise ValueError('2A/B RAW mismatch')
    pairs=[]; scene_rows=[]; groups=[]; stats={}
    ratio=extra.raw_scale_ratio
    bins=np.where(ratio < .95,'too_shallow',np.where(ratio > 1.05,'too_deep','within_5pct'))
    for method,s in scales.items():
        improved = rows[rows.method == method].set_index('sample_id').loc[raw.index]
        f=pd.DataFrame(dict(scene=raw.scene,raw_absrel=raw.abs_rel,calibrated_absrel=improved.abs_rel,
                            delta_absrel=improved.abs_rel-raw.abs_rel,delta_rmse=improved.rmse-raw.rmse,
                            delta_delta1=improved.delta1-raw.delta1,raw_scale_ratio=ratio,
                            calibrated_scale_ratio=ratio*s,
                            delta_abs_log_scale=abs(np.log(ratio*s))-abs(np.log(ratio)),scale_group=bins))
        f.index.name='sample_id';f['method']=method;pairs.extend(f.reset_index().to_dict('records'))
        g=f.groupby('scene').agg(images=('raw_absrel','size'),raw_absrel=('raw_absrel','mean'),
                  calibrated_absrel=('calibrated_absrel','mean'),delta_absrel=('delta_absrel','mean'),
                  delta_rmse=('delta_rmse','mean'),delta_delta1=('delta_delta1','mean')).reset_index()
        g['method']=method;scene_rows.extend(g.to_dict('records'))
        for name,v in f.groupby('scale_group'):
            groups.append(dict(method=method,group=name,images=len(v),raw_absrel=float(v.raw_absrel.mean()),
                               calibrated_absrel=float(v.calibrated_absrel.mean()),delta_absrel=float(v.delta_absrel.mean())))
        before=-extra.log_bias.to_numpy();after=before-np.log(s)
        stats[method]=dict(scale=float(s),images=change_counts(f.delta_absrel),scenes=change_counts(g.delta_absrel),
            raw_scale_closer=change_counts(f.delta_abs_log_scale),delta_absrel=float(f.delta_absrel.mean()),
            development_required_log_correction=quantiles(dev.mean_log_ratio),
            test_required_log_correction=quantiles(before),test_residual_log_correction=quantiles(after),
            worst_scenes=g.sort_values(['delta_absrel','scene'],ascending=[False,True]).head(5).to_dict('records'),
            best_scenes=g.sort_values(['delta_absrel','scene']).head(5).to_dict('records'))
    pd.DataFrame(pairs).to_csv(output/'per_image_changes.csv',index=False)
    pd.DataFrame(scene_rows).to_csv(output/'per_scene_changes.csv',index=False)
    pd.DataFrame(groups).to_csv(output/'scale_groups.csv',index=False)
    plt=plot_setup();fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].hist(dev.mean_log_ratio,bins=35,alpha=.5,density=True,label='795 development')
    axes[0].hist(-extra.log_bias,bins=35,alpha=.5,density=True,label='654 test')
    axes[0].set(xlabel='Required log correction: mean(log(GT / RAW))',ylabel='Density');axes[0].legend()
    for m in scales:
        p=pd.DataFrame([r for r in pairs if r['method']==m]);axes[1].scatter(p.raw_scale_ratio,p.delta_absrel,s=6,alpha=.4,label=m)
    axes[1].axhline(0,color='k',lw=.7);axes[1].set(xlabel='RAW median(prediction / GT)',ylabel='AbsRel(calibrated) - AbsRel(RAW)');axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/'scale_generalization.png',dpi=150);plt.close(fig)
    return dict(model=model,methods=stats,scene_aggregation='image means within each scene; global results remain image weighted',
                diagnostic_only=True,scale_groups='RAW median(pred/GT): <0.95, [0.95,1.05], >1.05; no refitting',
                log_correction='Positive means RAW is too shallow; residual = required - log(frozen scale); unclipped shape diagnostic, not official clipped accuracy')
