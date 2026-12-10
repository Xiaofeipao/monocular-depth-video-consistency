"""当前独立C v2的结果汇总与展示；不读取或比较C v1产物。"""
from collections import Counter
import csv
import numpy as np
from scipy.ndimage import binary_dilation
from src.common.provenance import refinement_protocol as c
from src.common.provenance import refinement_comparison as s
from src.common.metrics.scale_boundary import depth_edge_map, extract_profile
TABLES=('per_image','boundary','localization','profiles','texture')

def plot_case(output,key,rgb,prepared,depths,diagnostic):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    gt_edges=prepared['gt_maps'][diagnostic['boundary']['primary_ratio']]
    fig,axes=plt.subplots(2,4,figsize=(16,8))
    axes=axes.ravel();axes[0].imshow(rgb);axes[0].set_title('RGB / course crop')
    axes[1].imshow(gt_edges,cmap='gray');axes[1].set_title('GT log-depth edges / ratio 1.05')
    for ax,(method,z) in zip(axes[2:],depths.items()):
        edges=depth_edge_map(z,valid_mask=prepared['valid'],log_threshold=np.log(1.05))
        hit=edges&binary_dilation(gt_edges,structure=np.ones((3,3),bool))
        missed=gt_edges&~binary_dilation(edges,structure=np.ones((3,3),bool))
        image=rgb.astype(np.float32)/255*.55
        image[missed]=[.1,.3,1];image[edges&~hit]=[1,.1,.1];image[hit]=[.1,1,.1]
        ax.imshow(image);ax.set_title(method)
    for ax in axes:ax.axis('off')
    fig.suptitle(key+' / green: matched prediction; red: unmatched prediction; blue: missed GT (1 px)')
    fig.tight_layout();fig.savefig(output/f'edges_{key}.png',dpi=120);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    axes[0].imshow(rgb);axes[0].set_title('RGB')
    axes[1].imshow(prepared['gt'],vmin=.5,vmax=10,cmap='turbo');axes[1].set_title('GT (0.5-10 m)')
    regions=np.zeros((*prepared['gt'].shape,3),np.float32)
    regions[prepared['texture_masks']['textured_flat']]=[1,.3,.1]
    regions[prepared['texture_masks']['untextured_flat']]=[.1,.6,1]
    axes[2].imshow(regions);axes[2].set_title('Orange: textured flat; blue: control')
    for ax in axes:ax.axis('off')
    fig.tight_layout();fig.savefig(output/f'texture_{key}.png',dpi=120);plt.close(fig)
    if prepared['profiles']:
        profile=prepared['profiles'][0];side=diagnostic['profiles']['plateau_samples']
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for name,z in [('GT',prepared['gt']),*depths.items()]:
            line=extract_profile(z,profile);x=np.arange(len(line))-profile['radius_px']
            axes[0].plot(x,line,label=name)
            lo,hi=np.median(line[:side]),np.median(line[-side:])
            if abs(hi-lo)>1e-10:axes[1].plot(x,(line-lo)/(hi-lo),label=name)
        axes[0].set_ylabel('Depth (m)');axes[1].set_ylabel('Own-plateau normalized shape (diagnostic)')
        for ax in axes:ax.set_xlabel('Offset along fixed GT cross-section (px)');ax.legend(fontsize=7)
        fig.suptitle(key+f" / crop (y={profile['y']}, x={profile['x']}, axis={profile['axis']})")
        fig.tight_layout();fig.savefig(output/f'profile_{key}.png',dpi=120);plt.close(fig)

def profile_summary(rows,method):
    current=[r for r in rows if r['method']==method]
    raw={(r['sample_id'],r['profile_id']):r for r in rows if r['method']=='RAW'}
    common=[]
    for r in current:
        baseline=raw[(r['sample_id'],r['profile_id'])]
        if r['status']=='measurable' and baseline['status']=='measurable':
            common.append(dict(sample_id=r['sample_id'],
                width_delta=r['width_10_90_px']-baseline['width_10_90_px'],
                localization_error_delta=r['absolute_midpoint_error_px']-baseline['absolute_midpoint_error_px']))
    return dict(selected_profiles=len(current),status_counts=dict(Counter(r['status'] for r in current)),
        metrics={field:s.describe(current,field) for field in ('width_10_90_px','width_excess_px',
                    'absolute_midpoint_error_px','contrast_ratio_to_gt')},
        jointly_measurable_with_RAW=dict(profiles=len(common),
            width_delta=s.describe(common,'width_delta'),
            localization_error_delta=s.describe(common,'localization_error_delta')))

def summary(tables,cfg):
    methods=cfg['methods'];rows=tables['per_image']
    result=dict(samples=len(rows)//len(methods),means=c.means(rows,c.METRICS),diagnostics={},
        paired_scene_deltas=s.paired(rows,methods,['abs_rel','si_boundary_f1','primary_f1',
            'gt_edge_distance_capped_px','texture_spurious_fraction','control_spurious_fraction'],
            cfg['bootstrap_resamples'],cfg['bootstrap_seed']),
        parameters=cfg['classical'],diagnostic_depth='Unclipped native-scale arrays; course scoring alone clips',
        timing='Classic CPU float64->float32, first image warmed once; all methods measured within this independent run',
        limitation='Fixed descriptive controls, no tuning or guaranteed texture suppression; same inspected NYUv2 test split')
    for method in methods:
        current=[r for r in rows if r['method']==method]
        textures={region:[r for r in tables['texture'] if r['method']==method and r['region']==region]
                  for region in ('textured_flat','untextured_flat')}
        result['diagnostics'][method]=dict(
            primary={field:s.describe(current,field) for field in ('primary_precision','primary_recall','primary_f1',
                'gt_edge_distance_capped_px','prediction_edge_spurious_beyond_3px_fraction')},
            profiles=profile_summary(tables['profiles'],method),
            texture={region:dict(image_macro=s.describe(rr,'spurious_edge_fraction'),
                mask_pixels=sum(r['mask_pixels'] for r in rr),
                predicted_edge_pixels=sum(r['predicted_edge_pixels'] for r in rr)) for region,rr in textures.items()},
            processing=dict(backend=current[0]['postprocess_backend'],mean_seconds=float(np.mean([r['postprocess_seconds'] for r in current]))))
    return result


def write_tables(output,tables):
    for name,rows in tables.items():
        if rows:c.write_csv(output/(name+'.csv'),rows)
        else:
            with (output/(name+'.csv')).open('w',newline='') as f:
                csv.writer(f).writerow(['sample_id','scene','method'])
