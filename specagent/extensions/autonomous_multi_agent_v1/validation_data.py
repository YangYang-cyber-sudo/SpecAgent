"""Read only verified historical development predictions; never called by Agent search."""
import hashlib
import json
import math
import zipfile
from pathlib import Path

from .critic import metrics
from .shadow_models import ARCHIVES,PROTEIN_PREFIX

PILOT_SHA='7197B64C44DBB6FDC635E2457F9218D9D641FE56A0EB0A1152A5F351E0549A9F'
OIL_ARCHIVES={1:('73E02825AE521C48A8A4481B7BA6440ACE80DC81001446AEC9854B30866521E3','4_scores/AGENT/SCORE.json'),
              2:('3DB004788A3B39628EEB337412E3014F3863159EDE710453F167E536F8D98C66','3_scores/AGENT/SCORE.json')}

def oil_model_relation(candidate):
    return 'DIFFERENT_MODEL_REFERENCE_ONLY' if candidate['candidate_id']!='352D0CCBDDFBF22100A4CABC8F720500965F08F68C35345056178E21DED732CD' else 'SAME_CANDIDATE_DIFFERENT_FITTED_MODEL'

def _archive(path,expected):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest().upper()!=expected:raise ValueError('HISTORICAL_ARCHIVE_SHA_MISMATCH')
    import io
    return zipfile.ZipFile(io.BytesIO(raw))

def _check(rows,expected):
    if len(rows)!=expected['n'] or len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('HISTORICAL_SAMPLE_IDENTITY')
    calculated=metrics(rows)
    for k in ('RMSE','MAE','R2','BIAS'):
        if expected.get(k) is not None and not math.isclose(calculated[k],expected[k],rel_tol=1e-8,abs_tol=1e-10):raise ValueError('HISTORICAL_METRIC_MISMATCH:'+k)
    return calculated

def get(target, archive, paired_path=None, fold=None):
    if target in ('moisture','starch'):
        with _archive(archive,PILOT_SHA) as z:
            result=json.loads(z.read('pilot/RESULT.json'))['targets'][target];best=result['best'];prefix='pilot/runs/'+target+'/evaluations/'+best['receipt_id']+'/'
            receipt=json.loads(z.read(prefix+'receipt.json'));raw=z.read(prefix+'inner_predictions.json')
            if receipt!=best or hashlib.sha256(raw).hexdigest().upper()!=receipt['evidence']['inner_predictions.json'] or receipt['status']!='VALID':raise ValueError('HISTORICAL_RECEIPT_DRIFT')
            rows=json.loads(raw);m=_check(rows,receipt['inner_metrics'])
            if len(rows)!=64 or {r['inner_fold'] for r in rows}!={0,1,2}:raise ValueError('INNER_FOLD_IDENTITY')
            return {'target':target,'scope':'INNER_OOF','development_only_nonblind':True,'model_relation':'SAME_CANDIDATE_INNER_FOLD_MODELS_NOT_FINAL_REFIT','candidate':receipt['candidate'],'source_archive_sha256':PILOT_SHA,'receipt_id':receipt['receipt_id'],'metrics':m,'rows':rows}
    if target=='protein':
        if fold not in (None,0):raise ValueError('ONLY_F0_SCORE_RECEIPT_BOUND_OTHER_FOLDS_NOT_PROVIDED')
        with _archive(archive,ARCHIVES['protein']) as z:receipt=json.loads(z.read(PROTEIN_PREFIX+'SCORE_RECEIPT.json'))
        if receipt.get('exposure')!='DEVELOPMENT_ONLY_NOT_FINAL':raise ValueError('PROTEIN_SCORE_SCOPE')
        scope='DEVELOPMENT_OUTER';archive_sha=ARCHIVES['protein'];fold=0
    elif target=='oil':
        if fold not in OIL_ARCHIVES:raise ValueError('OIL_FOLD_MUST_BE_1_OR_2')
        archive_sha,name=OIL_ARCHIVES[fold]
        with _archive(archive,archive_sha) as z:receipt=json.loads(z.read(name))
        if receipt.get('scope')!='DEVELOPMENT_ONLY_NONBLIND' or receipt.get('target')!='oil' or receipt.get('fold')!=fold or receipt.get('arm')!='AGENT':raise ValueError('OIL_SCORE_SCOPE')
        scope='DEVELOPMENT_OUTER'
    else:raise ValueError('UNKNOWN_VALIDATION_TARGET')
    if paired_path is None:raise ValueError('PAIRED_PREDICTIONS_REQUIRED_NOT_PROVIDED')
    p=Path(paired_path)
    if any(any(token in part.lower() for token in ('holdout','final_test','private_scoring')) for part in p.parts):raise ValueError('HOLDOUT_OR_PRIVATE_PATH_DENIED')
    if p.name.lower() not in ('paired.json','paired_predictions.json'):raise ValueError('PAIRED_FILENAME_REQUIRED')
    raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest().upper()!=receipt['paired_sha']:raise ValueError('PAIRED_PREDICTION_SHA_MISMATCH')
    rows=json.loads(raw);m=_check(rows,receipt['metrics'])
    relation='PROTEIN_F0_BOUND_MODEL' if target=='protein' else oil_model_relation(receipt['selected']['candidate'])
    return {'target':target,'scope':scope,'development_only_nonblind':True,'model_relation':relation,
            'candidate':receipt['selected']['candidate'] if target=='oil' else 'PROTEIN_F0',
            'fold':fold,'source_archive_sha256':archive_sha,'paired_sha256':receipt['paired_sha'],'metrics':m,'rows':rows}
