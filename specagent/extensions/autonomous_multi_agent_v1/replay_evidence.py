"""Bind uploaded P01 to prior sealed evidence; never load models or call predict."""
import csv,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
from . import critic
from .scientific_evidence import check_contribution,check_chemistry
from .shadow_models import MODELS

ARCHIVE_SHA='FB14E6AB7FB2F96A6703AF2ED98B9120DDF63101B4741495F07E750CA2FA17A6'
P01_SPECTRUM_SHA='11258DEF7298B0BB2AF49432B5CE2D77F3FB59C6F72892B8D25F0090E5A6B548'
TARGETS=('moisture','oil','protein','starch')

def load_replay(archive_path, X, axis, sample_ids, history, independent_ood, run):
    X=np.asarray(X,dtype='<f8');axis=np.asarray(axis,float)
    if X.shape!=(1,700) or not np.isfinite(X).all() or not np.array_equal(axis,np.arange(1100.,2500.,2.)):raise ValueError('REPLAY_INPUT_AXIS_OR_SHAPE')
    if list(sample_ids)!=['CORN_P01'] or hashlib.sha256(X[0].tobytes()).hexdigest().upper()!=P01_SPECTRUM_SHA:raise ValueError('REPLAY_INPUT_IDENTITY_MISMATCH')
    raw=Path(archive_path).read_bytes()
    if hashlib.sha256(raw).hexdigest().upper()!=ARCHIVE_SHA:raise ValueError('REPLAY_ARCHIVE_IDENTITY_MISMATCH')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if len(z.namelist())!=len(set(z.namelist())):raise ValueError('REPLAY_DUPLICATE_MEMBER')
        manifest=json.loads(z.read('MANIFEST.json'));items={x['arcname']:x for x in manifest['files']}
        if len(items)!=manifest['count'] or manifest['scope']!='TRAINING_REPLAY_ONLY' or manifest['sample']!='CORN_P01':raise ValueError('REPLAY_MANIFEST_SCOPE')
        def verified(name):
            b=z.read(name);e=items[name]
            if len(b)!=e['bytes'] or hashlib.sha256(b).hexdigest().upper()!=e['sha256'].upper():raise ValueError('REPLAY_MEMBER_DRIFT:'+name)
            return b
        snapshot=json.loads(verified('RESULT.json'))
        if snapshot.get('scope')!='TRAINING_REPLAY_ONLY' or snapshot.get('new_fits')!=0 or snapshot.get('holdout_reads')!=0:raise ValueError('REPLAY_RESULT_SCOPE')
        results=snapshot.get('results',[])
        if len(results)!=4 or {v.get('target') for v in results}!=set(TARGETS):raise ValueError('REPLAY_TARGET_SET')
        saved=[];figures=[];critic_notes=[]
        for target in TARGETS:
            r=json.loads(verified('receipts/'+target+'_receipt.json'))
            if r!=next(v for v in results if v['target']==target) or r.get('model_sha256')!=MODELS[target] or r.get('status')!='TRAINING_REPLAY_ONLY' or r.get('sample_identity',{}).get('status')!='TRAINING_SAMPLE_CONFIRMED':raise ValueError('REPLAY_RECEIPT_BINDING:'+target)
            if r.get('output_screen',{}).get('status')!='OUTPUT_RANGE_UNVERIFIED':raise ValueError('REPLAY_RANGE_BOUNDARY')
            ood=critic.check_shadow(r,independent_ood);c=r.get('contribution',{})
            calc=check_contribution(c,r['raw_prediction'],target);chem=check_chemistry(c,history)
            rows=list(csv.DictReader(io.StringIO(verified('data/'+target+'_contribution.csv').decode('utf-8-sig'))))
            keys=(('wavelength_nm','axis_nm'),('vip','vip'),('coefficient_standardized_x_and_y','coefficient_standardized_x_and_y'),('coefficient_preprocessed_y_units','coefficient_preprocessed_y_units'),('local_contribution','local_contributions'))
            if len(rows)!=700 or any(not np.array_equal(np.asarray([float(row[k]) for row in rows]),np.asarray(c[v])) for k,v in keys):raise ValueError('REPLAY_CONTRIBUTION_CSV_MISMATCH:'+target)
            for kind in ('vip','standardized_coefficient','local_contribution'):
                for ext in ('png','svg'):
                    name='figures_600dpi/'+target+'_'+kind+'.'+ext
                    figures.append((name,verified(name)))
            i=int(np.argmax(np.asarray(c['vip'])));band=max(c['intervals'],key=lambda b:abs(b['local_contribution']))
            saved.append({'target':target,'status':'HISTORICAL_TRAINING_REPLAY_ONLY','model_sha256':r['model_sha256'],'candidate':r['candidate'],
                'raw_prediction':r['raw_prediction'],'output_screen':r['output_screen'],'sample_identity':r['sample_identity'],'ood':r['ood'],
                'global_peak_vip':{'wavelength_nm':c['axis_nm'][i],'vip':c['vip'][i]},
                'largest_local_among_15':{'lo_nm':band['lo_nm'],'hi_nm':band['hi_nm'],'contribution':band['local_contribution']},
                'chemical_candidates':c['chemical_candidates'],'original_receipt':'receipts/'+target+'_receipt.json'})
            critic_notes.append({'target':target,'ood':ood,'additivity':calc,'chemistry_mapping':chem,'formula_independent':'NOT_VERIFIED_MODEL_ARRAYS_NOT_IN_ARCHIVE',
                'verdict':'ABSTAIN_FORMAL_QUANTITATION','reasons':['OUTPUT_RANGE_UNVERIFIED','TRAINING_REPLAY_ONLY']})
        folder=Path(run)/'sealed_replay_figures';folder.mkdir(exist_ok=False)
        for name,b in figures:(folder/Path(name).name).write_bytes(b)
    return {'scope':'HISTORICAL_TRAINING_REPLAY_ONLY','archive_sha256':ARCHIVE_SHA,'sample_sha256_f64':P01_SPECTRUM_SHA,
            'targets':saved,'critic_checks':critic_notes,'figure_dir':'sealed_replay_figures','new_predict_calls':0,'new_fits':0,
            'independent_validation':False,'limitation':'Output ranges, units, dry/wet basis and input instrument identity unverified; no new model prediction.'}
