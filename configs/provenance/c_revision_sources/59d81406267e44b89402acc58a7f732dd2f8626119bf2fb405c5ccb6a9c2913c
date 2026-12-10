#!/usr/bin/env python3
"""C v2：开发集场景划分→六候选选参/独立验证→冻结→正式对比/数值重放。"""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import sys
import time
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common.provenance import refinement_protocol as c
from src.common.provenance import refinement_comparison as study
from src.part3_c_v2 import reporting as reporting
from pipelines.part3_c_v2 import common as v
from src.part3_c_v2.refine import Parameters, refine
from src.part3_c_v2.controls import apply as classical
from src.part3_c_v2.diagnostics import prepare as prepare_diagnostics, analyze

MECHANISM_FIELDS = ('gate_active_fraction', 'gate_gt_edge_coverage', 'flat_denoise_fraction',
                    'rgb_localization_fraction', 'mean_absolute_log_change', 'bound_active_fraction')


def output_path(cfg, model, stage):
    return ROOT/cfg['output_root']/model/(stage+'_v1')


def check(cfg, base, mc, diagnostic, model):
    """Quick read-only presence/source check, not a full SHA/score verification."""
    folder = ROOT/cfg['development_root']/model/'development_v1'
    record = c.read_json(folder/'run_metadata.json')
    if record['model'] != model or record['kind'] != 'b_development' or not record['formal_complete']:
        raise ValueError('Full correct-model native development predictions required')
    c.validate_sources(folder, record, c.sources())
    if len(list((folder/'predictions').glob('*.npz'))) != 795:
        raise ValueError('Require 795 development predictions')
    source=ROOT/base['models'][model]['baseline']
    if len(list((source/'predictions').glob('*.npz')))!=654:
        raise ValueError('Full native test predictions required')
    return dict(passed=True, scope='Presence/count/source only; full hashes checked by prepare/evaluate',
                development_predictions=795, test_predictions=654, backend='CPU; no inference or training')


def prepare(output, cfg, base, mc, model):
    folder = ROOT/cfg['development_root']/model/'development_v1'
    parent = c.checked(folder, 'b_development')
    if parent['model'] != model:
        raise ValueError('Wrong development model')
    predictions = c.read_csv(folder/'predictions.csv')
    if len(predictions) != 795 or len({r['sample_id'] for r in predictions}) != 795:
        raise ValueError('Invalid development prediction identities')
    samples = []
    with c.dataset(mc, development=True) as data:
        for i, index in enumerate(data.test_indices_1based):
            samples.append(SimpleNamespace(test_position=i, matlab_index_1based=int(index),
                           scene=data._decode_reference_string('scenes', int(index)-1)))
    with c.dataset(mc) as data:
        test_scenes = {data._decode_reference_string('scenes', int(i)-1) for i in data.test_indices_1based}
        if {s.scene for s in samples} & test_scenes:
            raise ValueError('Development/test scene overlap')
    rows = v.partition(samples, cfg)
    for row, source in zip(rows, predictions, strict=True):
        if (row['sample_id'] != source['sample_id'] or row['position'] != int(source['position'])
                or row['matlab_index'] != int(source['matlab_index'])):
            raise ValueError('Development identity mismatch')
        row.update(rgb_sha256=source['rgb_sha256'], prediction_sha256=source['prediction_sha256'])
    inputs = {str(folder/'run_metadata.json'): c.sha(folder/'run_metadata.json'),
              str(folder/'predictions.csv'): c.sha(folder/'predictions.csv')}
    record = v.begin(output, 'c_v2_prepared', cfg, model, inputs, [folder],
                     development_predictions=str(folder), test_images_used_for_selection=0)
    try:
        c.write_csv(output/'development_manifest.csv', rows)
        c.write_json(output/'partition.json', {subset: dict(
            images=sum(r['subset'] == subset for r in rows),
            scenes=len({r['scene'] for r in rows if r['subset'] == subset}))
            for subset in ('tune', 'validation')})
        v.seal(output, record, True)
    except BaseException as exc:
        c.failed(output, exc); raise


def manifest(prepared, cfg, model):
    record = v.checked(prepared, 'c_v2_prepared')
    if record['model'] != model or not c.same_config(record['config'], cfg):
        raise ValueError('Prepared model/config differs')
    return c.read_csv(prepared/'development_manifest.csv'), Path(record['development_predictions'])


def preparation(sample, data, diagnostic):
    settings = yaml.safe_load((ROOT/diagnostic['diagnostic_config']).read_text())
    index = sample.matlab_index_1based-1
    labels = np.asarray(data.file['labels'][index]).T[c.CROP]
    instances = np.asarray(data.file['instances'][index]).T[c.CROP]
    result = prepare_diagnostics(sample.depth_m[c.CROP], sample.rgb[c.CROP], labels, instances,
                                 settings, diagnostic['texture'])
    return result, settings


def measures(z, sample, prepared, settings, diagnostic, method, digest, seconds=0, mechanism=None):
    values = c.score(z, sample.depth_m)
    extra, tables = analyze(z[c.CROP], prepared, settings, diagnostic['texture'])
    ids = dict(sample_id=c.stem(sample),
               scene=sample.scene, method=method)
    row = dict(**ids, source_prediction_sha256=digest, postprocess_seconds=seconds,
               postprocess_backend='CPU_float64_to_float32', peak_gpu_memory_bytes=None,
               **values, **extra)
    row.update({name: None for name in MECHANISM_FIELDS})
    row.update(cpu_postprocess_seconds=None, cpu_reference_max_abs_difference_m=None)
    if mechanism is not None:
        maps = {name: a[c.CROP] for name, a in mechanism.items()}
        edges = prepared['gt_maps'][settings['boundary']['primary_ratio']]
        near = cv2.dilate((maps['gate'] > 1e-4).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        row.update(gate_active_fraction=float(np.mean(maps['gate'] > 1e-4)),
            gate_gt_edge_coverage=float(np.mean(near[edges])) if edges.any() else None,
            flat_denoise_fraction=float(np.mean(maps['flat_weight'] > 1e-4)),
            rgb_localization_fraction=float(np.mean((abs(maps['rgb_shift_px']) > 1e-4) & (maps['gate'] > 1e-4))),
            mean_absolute_log_change=float(np.mean(abs(maps['log_change']))),
            bound_active_fraction=float(np.mean(maps['bound_active'])))
    return row, {name: [dict(**ids, **r) for r in rr] for name, rr in tables.items()}


def development_pass(rows, folder, cfg, mc, diagnostic, subset, selection=None, limit=None, model=None):
    chosen = [r for r in rows if r['subset'] == subset]
    if limit is not None:
        if not 1 <= limit <= len(chosen):
            raise ValueError('Development limit must be within each subset')
        chosen = chosen[:limit]
    methods = ['RAW', *[r['id'] for r in cfg['candidates']]] if subset == 'tune' else [
        'RAW', 'C_v2', 'C_v2_no_sharpen', 'C_v2_no_RGB']
    tables = {name: [] for name in reporting.TABLES}
    with c.dataset(mc, development=True) as data:
        for number, identity in enumerate(chosen):
            sample = data.get_test_sample(int(identity['position']))
            key = c.development_stem(sample)
            if (key != identity['sample_id'] or sample.scene != identity['scene']
                    or hashlib.sha256(sample.rgb.tobytes()).hexdigest() != identity['rgb_sha256']):
                raise ValueError('Development RGB/scene identity differs')
            path = folder/'predictions'/(key+'.npz')
            if c.sha(path) != identity['prediction_sha256']:
                raise ValueError('Development prediction SHA differs')
            raw = study.read_depth(path)
            prepared, settings = preparation(sample, data, diagnostic)
            for method in methods:
                mechanism = None
                if method == 'RAW':
                    z = raw
                elif subset == 'tune':
                    z, mechanism = refine(raw, sample.rgb, v.parameters(cfg, method), return_diagnostics=True)
                else:
                    z, mechanism = refine(raw, sample.rgb, v.parameters(cfg, selection), method=method, return_diagnostics=True)
                row, diagnostics = measures(z, sample, prepared, settings, diagnostic, method,
                                             identity['prediction_sha256'], mechanism=mechanism)
                # train identity is kept separate from the similarly indexed test split.
                row['sample_id'] = key
                tables['per_image'].append(row)
                for name, rr in diagnostics.items():
                    for r in rr:
                        r['sample_id'] = key
                    tables[name].extend(rr)
            if number % 25 == 0:
                print(f'{subset}: {number+1}/{len(chosen)}', flush=True)
    return tables, methods


def summarize(tables, cfg, methods):
    settings = dict(cfg, methods=methods, classical={})
    result = reporting.summary(tables, settings)
    result['parameters'] = dict(fixed=cfg['fixed'], candidates=cfg['candidates'])
    result['timing'] = 'CPU postprocessing only; no model inference. Development pass not timed.'
    result['limitation'] = 'Exploratory redesign after inspecting earlier test results; no fresh external confirmation.'
    result['mechanism'] = {method: {name: study.describe(
        [r for r in tables['per_image'] if r['method'] == method], name) for name in MECHANISM_FIELDS}
        for method in methods}
    result['same_backend_cpu_timing'] = {method: study.describe(
        [r for r in tables['per_image'] if r['method'] == method], 'cpu_postprocess_seconds')
        for method in methods}
    common = v.common_profiles(tables['profiles'], methods)
    rows = common.pop('rows')
    common['metrics'] = {method: {field: study.describe([r for r in rows if r['method'] == method], field)
                                for field in ('width_10_90_px', 'absolute_midpoint_error_px')}
                         for method in methods}
    common['paired_scene_deltas'] = {}
    # paired() expects one row/image; average multiple profiles first.
    if rows:
        aggregate = []
        for method in methods:
            images = sorted({r['sample_id'] for r in rows if r['method'] == method})
            for key in images:
                group = [r for r in rows if r['method'] == method and r['sample_id'] == key]
                aggregate.append(dict(sample_id=key, scene=group[0]['scene'], method=method,
                    **{field: float(np.mean([r[field] for r in group]))
                       for field in ('width_10_90_px', 'absolute_midpoint_error_px')}))
        common['paired_scene_deltas'] = study.paired(aggregate, methods,
            ['width_10_90_px', 'absolute_midpoint_error_px'], cfg['bootstrap_resamples'], cfg['bootstrap_seed'])
    result['all_methods_common_profiles'] = common
    if 'C_v2' in methods:
        means = result['means']; width = common['metrics']
        w = {m: width[m]['width_10_90_px']['mean'] for m in methods}
        result['mean_targets'] = dict(
            si_above_RAW=means['C_v2']['si_boundary_f1'] > means['RAW']['si_boundary_f1'],
            width_below_RAW=w['C_v2'] < w['RAW'] if common['profiles'] else None,
            interpretation='Mean signs only. Report CIs, location, coverage, texture, metric depth and failures too; no automatic acceptance/fallback.')
    return result


def save_tables(output, tables):
    output.mkdir(parents=True, exist_ok=True)
    reporting.write_tables(output, tables)


def develop(output, prepared, cfg, mc, diagnostic, model, limit=None):
    rows, folder = manifest(prepared, cfg, model)
    record = v.begin(output, 'c_v2_development', cfg, model, {}, [prepared], limit=limit,
                     test_images_used_for_selection=0, validation_used_for_selection=False)
    try:
        tune, methods = development_pass(rows, folder, cfg, mc, diagnostic, 'tune', limit=limit, model=model)
        selection = v.rank_candidates(tune['per_image'], tune['profiles'], [r['id'] for r in cfg['candidates']])
        save_tables(output/'tune', tune)
        c.write_json(output/'tune/summary.json', summarize(tune, cfg, methods))
        # Chosen from tune, and written BEFORE any validation scores are computed.
        c.write_json(output/'selection_before_validation.json', selection)
        validation, methods = development_pass(rows, folder, cfg, mc, diagnostic, 'validation',
                                               selection['selected'], limit=limit, model=model)
        save_tables(output/'validation', validation)
        c.write_json(output/'validation/summary.json', summarize(validation, cfg, methods))
        v.seal(output, record, limit is None)
    except BaseException as exc:
        c.failed(output, exc); raise


def freeze(output, development, cfg, model):
    parent = v.checked(development, 'c_v2_development')
    if parent['model'] != model or not c.same_config(parent['config'], cfg):
        raise ValueError('Development model/config differs')
    selection = c.read_json(development/'selection_before_validation.json')
    tables = {name: c.read_csv(development/'tune'/(name+'.csv')) for name in reporting.TABLES}
    # Convert numeric CSV fields needed for common support and ranking.
    rows = numeric_tables(tables)
    replay = v.rank_candidates(rows['per_image'], rows['profiles'], [r['id'] for r in cfg['candidates']])
    v.equivalent(selection, replay, 'development-only selection')
    record = v.begin(output, 'c_v2_frozen', cfg, model, {}, [development],
                     test_images_used_for_selection=0, validation_used_for_selection=False)
    try:
        c.write_json(output/'frozen_parameters.json', dict(model=model, selected=selection['selected'],
            parameters=asdict(v.parameters(cfg, selection['selected'])), selection=selection,
            validation_mean_targets=c.read_json(development/'validation/summary.json')['mean_targets'],
            test_images_used_for_selection=0, validation_used_for_selection=False,
            failed_validation_does_not_replace_method_with_RAW=True))
        v.seal(output, record, True)
    except BaseException as exc:
        c.failed(output, exc); raise


def numeric_tables(tables):
    string_fields = {'sample_id', 'scene', 'method', 'source_prediction_sha256',
                     'postprocess_backend', 'status', 'axis', 'region'}
    return {name: [{key: (value if key in string_fields else None if value == '' else value == 'True' if value in ('True', 'False') else float(value))
                    for key, value in row.items()} for row in rows] for name, rows in tables.items()}


def frozen_parameters(folder, cfg, model, record=None):
    record = record or c.read_json(folder/'run_metadata.json')
    if (record['kind'] != 'c_v2_frozen' or record['model'] != model
            or not record['formal_complete'] or not c.same_config(record['config'], cfg)):
        raise ValueError('Wrong frozen v2 identity/config')
    development = Path(record['parents'][0])
    rows = numeric_tables({name: c.read_csv(development/'tune'/(name+'.csv')) for name in reporting.TABLES})
    selection = v.rank_candidates(rows['per_image'], rows['profiles'], [r['id'] for r in cfg['candidates']])
    v.equivalent(selection, c.read_json(development/'selection_before_validation.json'), 'frozen selection')
    saved = c.read_json(folder/'frozen_parameters.json')
    if (saved['model'] != model or saved['selected'] != selection['selected']
            or saved['parameters'] != asdict(v.parameters(cfg, selection['selected']))
            or saved['test_images_used_for_selection'] != 0 or saved['validation_used_for_selection']):
        raise ValueError('Frozen parameters differ from development-only selection')
    v.equivalent(saved['selection'], selection, 'frozen selection binding')
    return Parameters(**saved['parameters'])


def evaluation_pass(output,cfg,base,mc,diagnostic,model,source,params,limit=None,verify=False):
    tables={name:[] for name in reporting.TABLES}
    saved={(r['sample_id'],r['method']):r for r in c.read_csv(output/'per_image.csv')} if verify else {}
    with c.dataset(mc) as data:
        for i in c.positions(len(data),limit):
            sample=data.get_test_sample(i);key=c.stem(sample)
            raw,digest=c.native(source,sample)
            prepared,settings=preparation(sample,data,diagnostic);images={}
            for method in cfg['methods']:
                seconds=0.;mechanism=None
                if method=='RAW':z=raw
                else:
                    path=output/'predictions'/method/(key+'.npz')
                    def operation():
                        if method in ('Gaussian_log','RGB_guided_log'):
                            return classical(method,raw,sample.rgb,diagnostic['classical']),None
                        return refine(raw,sample.rgb,params,method=method,return_diagnostics=True)
                    if verify:
                        z=study.read_depth(path);replay,mechanism=operation()
                        c.assert_close(z,replay,'Independent method CPU replay/'+method)
                        seconds=float(saved[key,method]['postprocess_seconds'])
                    else:
                        if i==0:operation()
                        start=time.perf_counter();z,mechanism=operation();seconds=time.perf_counter()-start
                        path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,depth_m=c.valid_depth(z))
                row,measures_=measures(z,sample,prepared,settings,diagnostic,method,digest,seconds,mechanism)
                row['cpu_postprocess_seconds']=seconds
                row['cpu_reference_max_abs_difference_m']=None
                if verify:
                    value=saved[key,method]['cpu_reference_max_abs_difference_m']
                    row['cpu_reference_max_abs_difference_m']=float(value) if value else None
                tables['per_image'].append(row)
                for name,rr in measures_.items():tables[name].extend(rr)
                images[method]=z[c.CROP]
                if not verify and i in cfg['case_positions'] and method=='C_v2':
                    plot_mechanism(output,key,mechanism,params.max_log_change)
            if not verify and i in cfg['case_positions']:
                for name,methods in [('main',['RAW','C_v2']),('controls',cfg['methods'])]:
                    destination=output/'visualization'/name;destination.mkdir(parents=True,exist_ok=True)
                    reporting.plot_case(destination,key,sample.rgb[c.CROP],prepared,
                        {m:images[m] for m in methods},settings)
            if i%25==0:print(f'Independent C v2 {i+1}/{len(data)}',flush=True)
    return tables


def plot_mechanism(output, key, maps, bound):
    from matplotlib import pyplot as plt
    fields = [('gate', 0, 1), ('rgb_confidence', 0, 1), ('rgb_shift_px', -.35, .35),
              ('flat_weight', 0, .10), ('log_change', -bound, bound), ('bound_active', 0, 1)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (name, low, high) in zip(axes.flat, fields):
        a = ax.imshow(maps[name][c.CROP], vmin=low, vmax=high,
                      cmap='coolwarm' if low < 0 else 'viridis')
        ax.set_title(name);ax.axis('off');fig.colorbar(a, ax=ax, shrink=.8)
    fig.tight_layout()
    destination = output/'visualization/mechanism';destination.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination/(key+'.png'), dpi=150);plt.close(fig)


def evaluate(output, frozen, cfg, base, mc, diagnostic, model, limit=None):
    parent = v.checked(frozen, 'c_v2_frozen')
    if parent['model'] != model or not c.same_config(parent['config'], cfg):
        raise ValueError('Frozen model/config differs')
    source, _, inputs = c.baseline_files(base, model, mc)
    inputs.update(c.resources(base, model, mc))
    params = frozen_parameters(frozen, cfg, model, parent)
    record = v.begin(output, 'c_v2_evaluation', cfg, model, inputs, [frozen], limit=limit)
    try:
        tables = evaluation_pass(output, cfg, base, mc, diagnostic, model, source, params, limit)
        save_tables(output, tables)
        c.write_json(output/'summary.json', summarize(tables, cfg, cfg['methods']))
        v.seal(output, record, limit is None)
    except BaseException as exc:
        c.failed(output, exc); raise


def verify(output, cfg, base, mc, diagnostic, model):
    record = v.checked(output, full=False)
    if record['model'] != model or not c.same_config(record['config'], cfg):
        raise ValueError('Run model/config differs')
    if record['kind'] == 'c_v2_development':
        prepared = Path(record['parents'][0])
        rows, folder = manifest(prepared, cfg, model)
        tune, methods = development_pass(rows, folder, cfg, mc, diagnostic, 'tune', limit=record['limit'], model=model)
        selection = v.rank_candidates(tune['per_image'], tune['profiles'], [r['id'] for r in cfg['candidates']])
        v.equivalent(selection, c.read_json(output/'selection_before_validation.json'), 'selection replay')
        validation, vm = development_pass(rows, folder, cfg, mc, diagnostic, 'validation', selection['selected'], record['limit'], model=model)
        for name, tables, names in [('tune', tune, methods), ('validation', validation, vm)]:
            for table, rows in tables.items():
                study.table_equal(rows, c.read_csv(output/name/(table+'.csv')))
            v.equivalent(summarize(tables, cfg, names), c.read_json(output/name/'summary.json'), 'development summary')
    elif record['kind'] == 'c_v2_evaluation':
        frozen=Path(record['parents'][0])
        params = frozen_parameters(frozen, cfg, model)
        source = ROOT/base['models'][model]['baseline']
        tables = evaluation_pass(output, cfg, base, mc, diagnostic, model, source, params, record['limit'], verify=True)
        for name, rows in tables.items():
            study.table_equal(rows, c.read_csv(output/(name+'.csv')))
        v.equivalent(summarize(tables, cfg, cfg['methods']), c.read_json(output/'summary.json'), 'evaluation summary')
    elif record['kind'] == 'c_v2_frozen':
        frozen_parameters(output, cfg, model, record)
        return dict(passed=True, kind=record['kind'], formal_complete=record['formal_complete'],
                    selected_only_on_development=True, frozen_parameter_binding_replayed=True,
                    scope='Tune table selection and parameter binding; no new array/GT replay')
    else:
        raise ValueError('verify expects development, frozen or evaluation run')
    return dict(passed=True, kind=record['kind'], formal_complete=record['formal_complete'],
                selected_only_on_development=True, all_refined_predictions_and_GT_diagnostics_replayed=True,
                scope='All five non-RAW methods and all GT diagnostics replayed within this independent run')


def smoke(output, cfg, mc, diagnostic, model):
    """Two development images, one predeclared candidate; never parameter selection."""
    folder = ROOT/cfg['development_root']/model/'development_v1'
    source = c.read_json(folder/'run_metadata.json')
    c.validate_sources(folder, source, c.sources())
    if source['model'] != model:
        raise ValueError('Wrong smoke development source')
    ids = c.read_csv(folder/'predictions.csv')[:2]
    inputs = {str(folder/'run_metadata.json'): c.sha(folder/'run_metadata.json')}
    for row in ids:
        path = folder/'predictions'/(row['sample_id']+'.npz')
        if c.sha(path) != row['prediction_sha256']:
            raise ValueError('Smoke raw checksum differs')
        inputs[str(path)] = row['prediction_sha256']
    mc_path = ROOT/'configs/part3_c_v2/direction_c.yaml'
    inputs[str(mc_path)] = c.sha(mc_path)
    record = v.begin(output, 'c_v2_smoke', cfg, model, inputs,
                     samples=2, candidate='gain160_cap040', parameter_selection=False,
                     source_scope='Only two native development arrays; not the full development parent audit')
    try:
        methods = ['RAW', 'C_v2', 'C_v2_no_sharpen', 'C_v2_no_RGB']
        tables = {name: [] for name in reporting.TABLES}
        with c.dataset(mc, development=True) as data:
            for row in ids:
                sample = data.get_test_sample(int(row['position']))
                if hashlib.sha256(sample.rgb.tobytes()).hexdigest() != row['rgb_sha256']:
                    raise ValueError('Smoke RGB differs')
                key = c.development_stem(sample)
                raw = study.read_depth(folder/'predictions'/(key+'.npz'))
                prepared, settings = preparation(sample, data, diagnostic)
                images = {}
                for method in methods:
                    mechanism = None
                    if method == 'RAW':z = raw
                    else:z, mechanism = refine(raw, sample.rgb, v.parameters(cfg, 'gain160_cap040'), method=method, return_diagnostics=True)
                    metric, diag = measures(z, sample, prepared, settings, diagnostic, method, row['prediction_sha256'], mechanism=mechanism)
                    metric['sample_id'] = key;tables['per_image'].append(metric)
                    for name, rr in diag.items():
                        for r in rr:r['sample_id'] = key
                        tables[name].extend(rr)
                    images[method] = z[c.CROP]
                    if method == 'C_v2':plot_mechanism(output, key, mechanism, .04)
                destination = output/'visualization'
                destination.mkdir(exist_ok=True)
                reporting.plot_case(destination, key, sample.rgb[c.CROP], prepared, images, settings)
        save_tables(output, tables)
        c.write_json(output/'summary.json', summarize(tables, cfg, methods))
        v.seal(output, record, False)
    except BaseException as exc:
        c.failed(output, exc);raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'smoke', 'prepare', 'develop', 'freeze', 'evaluate', 'verify'])
    parser.add_argument('--model', choices=['depth_pro', 'unidepth_v2'], required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/part3_c_v2/direction_c.yaml')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--development', type=Path)
    parser.add_argument('--frozen', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args(); cv2.setNumThreads(1)
    cfg, base, mc, diagnostic = v.configuration(args.config, args.model)
    if args.limit is not None and args.action not in ('develop', 'evaluate'):
        parser.error('--limit only applies to develop/evaluate')
    output = (args.output_dir or output_path(cfg, args.model,
        {'prepare': 'prepared', 'develop': 'development', 'freeze': 'frozen', 'evaluate': 'evaluation'}.get(args.action, args.action))).resolve()
    if args.action == 'check':
        print(check(cfg, base, mc, diagnostic, args.model)); return
    if args.action == 'smoke':
        smoke(output, cfg, mc, diagnostic, args.model); return
    if args.action == 'verify':
        if not args.run:
            parser.error('--run is required')
        c.report(args.run, verify(args.run.resolve(), cfg, base, mc, diagnostic, args.model), args.report); return
    if args.action == 'prepare':
        prepare(output, cfg, base, mc, args.model)
    elif args.action == 'develop':
        develop(output, (args.prepared or output_path(cfg, args.model, 'prepared')).resolve(),
                cfg, mc, diagnostic, args.model, args.limit)
    elif args.action == 'freeze':
        freeze(output, (args.development or output_path(cfg, args.model, 'development')).resolve(), cfg, args.model)
    else:
        evaluate(output, (args.frozen or output_path(cfg, args.model, 'frozen')).resolve(),
                 cfg, base, mc, diagnostic, args.model, args.limit)


if __name__ == '__main__':
    main()
