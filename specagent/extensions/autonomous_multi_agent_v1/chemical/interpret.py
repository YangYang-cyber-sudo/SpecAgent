"""Read-only, deterministic bridge from V3 inner-CV evidence to candidate assignments.

No estimator, model weights, query truth, network or LLM is accessed.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA = '048CD8927E216964512C76600B3DB1EA4825F993C689714516958CC5217D90CB'
TRAIN_FILES = ('BAND_ASSIGNMENT_EVIDENCE.csv', 'PLOT_DATA/bands.csv',
               'PLOT_DATA/band_rank_summary.csv', 'PLOT_DATA/fold_band_rank.csv')
PRIORITY = [(1700,1750), (2200,2250), (2300,2350)]

def sha(data):
    return hashlib.sha256(data).hexdigest().upper()

def csvrows(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline='')))

def load_v3(path):
    path = Path(path)
    # The digest is streamed; no extraction and no outer/query labels are opened.
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576), b''): h.update(block)
    if h.hexdigest().upper() != ARCHIVE_SHA: raise ValueError('V3_ARCHIVE_IDENTITY_MISMATCH')
    with zipfile.ZipFile(path) as z:
        if len(z.namelist()) != len(set(z.namelist())): raise ValueError('DUPLICATE_ZIP_MEMBER')
        manifest = json.loads(z.read('MANIFEST.json'))
        frozen = json.loads(z.read('TRAIN_SIDE_FROZEN.json'))
        if frozen.get('scope') != 'DEVELOPMENT_ONLY_NONBLIND' or frozen.get('fit_count') != 98:
            raise ValueError('UNEXPECTED_TRAIN_SIDE_CONTRACT')
        indexed = {x['arcname']:x for x in manifest['files']}
        data = {}
        for name in TRAIN_FILES:
            b = z.read(name)
            if name not in indexed or sha(b) != indexed[name]['sha256'].upper() or len(b) != indexed[name]['bytes'] or sha(b) != frozen['files'].get(name, '').upper():
                raise ValueError('TRAIN_SIDE_DIGEST_MISMATCH:' + name)
            data[name] = csvrows(b)
    bands = data['PLOT_DATA/bands.csv']
    if len(bands) != 90: raise ValueError('EXPECTED_90_INNER_BAND_ROWS')
    summary = {int(r['band']):r for r in data['PLOT_DATA/band_rank_summary.csv']}
    old_evidence = data['BAND_ASSIGNMENT_EVIDENCE.csv']
    fold_summary = data['PLOT_DATA/fold_band_rank.csv']
    if len(summary)!=15 or len(old_evidence)!=15 or len(fold_summary)!=30:
        raise ValueError('UNEXPECTED_V3_SUMMARY_SIZE')
    grouped = defaultdict(list)
    for row in bands: grouped[int(row['band'])].append(row)
    result = []
    for band, rows in sorted(grouped.items()):
        if len(rows)!=6 or {(int(r['fold']),int(r['inner'])) for r in rows} != {(f,i) for f in (1,2) for i in range(3)}:
            raise ValueError('INNER_MEMBERSHIP_MISMATCH')
        if len({(int(r['lo_nm']),int(r['hi_nm'])) for r in rows})!=1: raise ValueError('BAND_ID_MISMATCH')
        lo,hi = int(rows[0]['lo_nm']),int(rows[0]['hi_nm'])
        s=summary[band]
        if (int(s['lo_nm']),int(s['hi_nm'])) != (lo,hi): raise ValueError('SUMMARY_BAND_MISMATCH')
        for metric in ('mean_vip','mean_abs_standardized_coef','perm_delta_rmse','ablation_delta_rmse'):
            vals=[float(r[metric]) for r in rows]
            if not all(math.isfinite(v) for v in vals): raise ValueError('NONFINITE_METRIC')
            if not math.isclose(statistics.mean(vals),float(s[metric+'_mean']),rel_tol=1e-9,abs_tol=1e-12):
                raise ValueError('SUMMARY_VALUE_MISMATCH:'+metric)
        folds=[{'fold':int(r['fold']),'inner':int(r['inner']), 'vip':float(r['mean_vip']),
                'abs_coefficient':float(r['mean_abs_standardized_coef']),
                'permutation_delta_rmse':float(r['perm_delta_rmse']),
                'ablation_delta_rmse':float(r['ablation_delta_rmse'])} for r in rows]
        result.append({'lo_nm':lo,'hi_nm':hi,'folds':folds})
    labels={r['wavelength_range'].replace(' nm','').replace('–','-') for r in old_evidence}
    if labels != {f"{r['lo_nm']}-{r['hi_nm']}" for r in result}: raise ValueError('ORIGINAL_EVIDENCE_BANDS_MISMATCH')
    return {'material':'corn','axis_unit':'nm','axis_verified':True,'axis_evidence':'V3 frozen M5 analysis',
            'scope':'DEVELOPMENT_ONLY_NONBLIND','source_archive_sha256':ARCHIVE_SHA,'bands':result}

def interpret(data, library):
    """Reusable API: data bands contain lo_nm, hi_nm, and fold metrics.

    Literature matching requires verified wavelength identity; generic unlabelled
    materials are never asserted to be corn. No quantitative prediction is made.
    """
    if data.get('axis_unit') != 'nm' or data.get('axis_verified') is not True:
        raise ValueError('VERIFIED_NM_AXIS_REQUIRED')
    if not isinstance(data.get('axis_evidence'),str) or not data['axis_evidence'].strip():
        raise ValueError('AXIS_EVIDENCE_REQUIRED')
    if not isinstance(data.get('material'),str) or not data['material'].strip(): raise ValueError('MATERIAL_REQUIRED')
    if not isinstance(data.get('bands'),list) or not data['bands']: raise ValueError('BANDS_REQUIRED')
    seen=set(); output=[]
    for band in data['bands']:
        lo,hi=float(band['lo_nm']),float(band['hi_nm'])
        if not math.isfinite(lo) or not math.isfinite(hi) or not (700 <= lo < hi <= 2500): raise ValueError('INVALID_BAND_NM')
        if (lo,hi) in seen: raise ValueError('DUPLICATE_BAND')
        seen.add((lo,hi))
        fs=band.get('folds',[])
        if not fs: raise ValueError('FOLD_METRICS_REQUIRED')
        keys=[(f['fold'],f['inner']) for f in fs]
        if len(keys)!=len(set(keys)): raise ValueError('DUPLICATE_FOLD')
        metrics={}
        for key in ('vip','abs_coefficient','permutation_delta_rmse','ablation_delta_rmse'):
            values=[float(f[key]) for f in fs]
            if not all(math.isfinite(x) for x in values): raise ValueError('NONFINITE_METRIC')
            metrics[key]={'mean':statistics.mean(values),'sd_sample':statistics.stdev(values) if len(values)>1 else None,
                          'positive':sum(x>0 for x in values),'negative':sum(x<0 for x in values),'zero':sum(x==0 for x in values),'n':len(values)}
        matches=[]
        if data['material'].strip().lower() == 'corn':
            for claim in library['claims']:
                a,b=claim['lo_nm'],claim['hi_nm']
                overlap=max(0., min(hi,b)-max(lo,a))
                matched=(lo<=a<=hi) if claim['kind']=='POINT' else overlap>0
                if matched:
                    item=dict(claim); item['overlap_nm']=overlap if claim['kind']!='POINT' else None
                    item['overlap_fraction']=overlap/(hi-lo) if claim['kind']!='POINT' else None
                    item['reference']=library['sources'][claim['source']]
                    matches.append(item)
        output.append({'lo_nm':lo,'hi_nm':hi,'metrics':metrics,'folds':fs,'literature':matches,
                       'literature_status':'CANDIDATE_ONLY' if matches else 'UNKNOWN',
                       'overlapping_assignment':'MULTIPLE_CANDIDATE_ASSOCIATIONS' if len({m['family'] for m in matches})>1 else 'NOT_ESTABLISHED',
                       'model_evidence':'EXPLORATORY_INNER_CV', 'concentration_prediction':'NOT_PROVIDED'})
    output.sort(key=lambda x: (PRIORITY.index((x['lo_nm'],x['hi_nm'])) if (x['lo_nm'],x['hi_nm']) in PRIORITY else len(PRIORITY),x['lo_nm']))
    method_limit=('Paired deletion refits remove transformed features after full-spectrum SG1_SNV; permutation perturbs transformed validation features and can be out of distribution. Six inner fits are dependent. Model association is not causality or chemical identification.' if data.get('source_archive_sha256')==ARCHIVE_SHA else 'Source-specific preprocessing, deletion and permutation methods must be verified from upstream evidence. Do not assume independent folds, causal interpretation or chemical identification.')
    return {'schema':'NIR_INTERPRETATION_V1','scope':data.get('scope','UNSPECIFIED'),
            'source_archive_sha256':data.get('source_archive_sha256','NOT_PROVIDED'),
            'material':data['material'],'axis_unit':data['axis_unit'],'axis_verified':data['axis_verified'],
            'axis_evidence':data['axis_evidence'],'bands':output,
            'method_limit':method_limit,
            'no_new_fits':True,'no_llm_calls':True}

def write_outputs(result, out):
    out.mkdir(parents=True, exist_ok=True)
    (out/'agent_evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    fields=['wavelength_range','mean_vip','mean_abs_standardized_coefficient','permutation_delta_rmse','permutation_sd','permutation_positive','ablation_delta_rmse','ablation_sd','ablation_positive','observations','fold1_ablation_mean','fold2_ablation_mean','candidate_vibration','possible_chemical_bond','possible_constituent','literature_reference','evidence_strength','overlapping_assignment','overlap_nm','overlap_fraction','interpretation_limit']
    with (out/'BAND_CHEMICAL_EVIDENCE.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for b in result['bands']:
            ms=b['metrics']; fs=b['folds']; matches=b['literature'] or [None]
            for m in matches:
                foldavg=lambda n: statistics.mean([x['ablation_delta_rmse'] for x in fs if x['fold']==n]) if any(x['fold']==n for x in fs) else ''
                w.writerow({'wavelength_range':f"{b['lo_nm']:g}–{b['hi_nm']:g} nm", 'mean_vip':ms['vip']['mean'],
                    'mean_abs_standardized_coefficient':ms['abs_coefficient']['mean'],
                    'permutation_delta_rmse':ms['permutation_delta_rmse']['mean'],'permutation_sd':ms['permutation_delta_rmse']['sd_sample'],'permutation_positive':ms['permutation_delta_rmse']['positive'],
                    'ablation_delta_rmse':ms['ablation_delta_rmse']['mean'],'ablation_sd':ms['ablation_delta_rmse']['sd_sample'],'ablation_positive':ms['ablation_delta_rmse']['positive'],
                    'observations':len(fs),'fold1_ablation_mean':foldavg(1),'fold2_ablation_mean':foldavg(2),
                    'candidate_vibration':m['vibration'] if m else 'UNKNOWN','possible_chemical_bond':m['bond'] if m else 'UNKNOWN',
                    'possible_constituent':m['constituent'] if m else 'UNKNOWN',
                    'literature_reference':m['reference']['url'] if m else 'UNKNOWN',
                    'evidence_strength':m['level'] if m else 'UNKNOWN',
                    'overlapping_assignment':b['overlapping_assignment'],
                    'overlap_nm':m['overlap_nm'] if m else '', 'overlap_fraction':m['overlap_fraction'] if m else '',
                    'interpretation_limit':m['caveat'] if m else 'No matching verified source.'})
    context=('The V3 example derives from six dependent inner models across two reused development folds.' if result['source_archive_sha256']==ARCHIVE_SHA else 'Interpret the supplied fold structure and dependence according to its actual source; independence is not assumed.')
    lines=[f"# Band interpretation — {result['scope']}",'',
      'Deterministic evidence synthesis; no new model fits, LLM inference or quantitative content prediction. '+context,
      '',result['method_limit'],'','Positive ΔRMSE means larger error after perturbation or deletion; paired methods have different meanings.', '']
    for b in result['bands']:
        m=b['metrics']; p=m['permutation_delta_rmse']; a=m['ablation_delta_rmse']
        discord=sum((f['permutation_delta_rmse']>0 and f['ablation_delta_rmse']<0) or (f['permutation_delta_rmse']<0 and f['ablation_delta_rmse']>0) for f in b['folds'])
        lines += [f"## {b['lo_nm']:g}–{b['hi_nm']:g} nm",'',
            f"VIP mean {m['vip']['mean']:.5f}; permutation ΔRMSE {p['mean']:+.6f} ({p['positive']}/{p['n']} positive); refit-deletion ΔRMSE {a['mean']:+.6f} ({a['positive']}/{a['n']} positive).",
            f"The two methods have opposite nonzero directions in {discord}/{len(b['folds'])} paired inner fits; zero changes are not counted as opposite. Per-fold records are in agent_evidence.json; observations are not independent replicates."]
        for e in b['literature']:
            overlap=f"; envelope intersection {e['overlap_nm']:g} nm ({e['overlap_fraction']:.0%} of the queried interval)" if e['kind']!='POINT' else f"; approximate point {e['lo_nm']:g} nm"
            lines += [f"- {e['family']}: {e['vibration']}; bond {e['bond']}; possible constituent {e['constituent']} [{e['source']}]({e['reference']['url']}){overlap}. {e['caveat']}"]
        if not b['literature']:lines+=['- UNKNOWN: no verified matching entry in the current library.']
        lines+=['']
    lines += ['Literature assignments are hypotheses and can overlap. A model’s statistical contribution is not chemical causation or proof of a unique molecule. These 15 predefined windows do not cover all 700 channels.', '']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    p=argparse.ArgumentParser(); group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--v3-zip');group.add_argument('--input-json')
    p.add_argument('--out',required=True);args=p.parse_args()
    out=Path(args.out).resolve()
    if out == HERE or HERE in out.parents or out.exists(): raise SystemExit('Output must be a new directory outside the code tree; do not overwrite previous evidence.')
    data=load_v3(args.v3_zip) if args.v3_zip else json.loads(Path(args.input_json).read_text(encoding='utf-8'))
    library=json.loads((HERE/'evidence_library.json').read_text(encoding='utf-8'))
    write_outputs(interpret(data,library),out)
    print('INTERPRETATION_COMPLETE: no fits, LLM calls, query truth reads')

if __name__=='__main__':main()
