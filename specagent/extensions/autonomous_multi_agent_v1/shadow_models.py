"""Pinned Corn model archives, DEVELOPMENT_ONLY_SHADOW; no registration or fitting."""
import hashlib
import io
import json
import zipfile
import csv
from pathlib import Path

ARCHIVES={'targets':'CC4E8FDC4F7C44F11A731F63816C8A329E2F148C7F23F246DEE650CAD5EE5617',
          'protein':'F2AE094D0E1ADA8C894D6B2FFC20EE6679088EDF094F3E713356E9ACCC75117B'}
MODELS={'moisture':'AAF5A70F44BAB35772B9331697CD5D3EAB1349EF85DB105D23636ADC1B5D48B7',
        'oil':'768F07E06CF1A1CD5C168833DAFB11E7DBEC1AF47B62C86FC18A9191DFB8653E',
        'starch':'5B4A594654AC1AF941E953C12847F4BCD27602C6392A45014FAE4E1307B87F72',
        'protein':'0192A10F3BF5DDBF3C9776ACE13AE50E993EF5CD152FCA5783E0058FD54D8335'}
BINDINGS={'moisture':'1F5F728A8164EC8B2974C98CEAE3FE5679D2375F4434E4A305DB185A302DF3BB',
          'oil':'A29E00E4E04990974E34FD9DDA7BB9A38A5BF0B16FD7DF56E0DB55C2C37E5054',
          'starch':'63940004D659E8F8F927F190F23251A593B0AF1D9310A24DB2C95020FC392680'}
PROTEIN_PREFIX='assets/corn_m5_protein__frz_v283_outer_f0/'
TRAIN_SHA='8BF934E80269A0A7576FDD96C69C44FBF4EBFC4D3F8638D2C9413B1FD8D42924'
FOLD_SHA='3A10679779964BD05C0BC230D54980526EB142858FA2A5D06D94CF47795A5DE7'

def _sha(data):return hashlib.sha256(data).hexdigest().upper()

def _archive(path,identity):
    p=Path(path);raw=p.read_bytes()
    if _sha(raw)!=ARCHIVES[identity]:raise ValueError('SHADOW_ARCHIVE_SHA_MISMATCH:'+identity)
    z=zipfile.ZipFile(io.BytesIO(raw))
    if len(z.namelist())!=len(set(z.namelist())):z.close();raise ValueError('DUPLICATE_ARCHIVE_MEMBER')
    return z

def inspect_asset(target, target_archive, protein_archive):
    if target not in MODELS:raise ValueError('UNKNOWN_SHADOW_TARGET')
    from webapp.common import digest
    with _archive(protein_archive if target=='protein' else target_archive,'protein' if target=='protein' else 'targets') as z:
        prefix=PROTEIN_PREFIX if target=='protein' else 'models/'+target+'/'
        model=z.read(prefix+'selected_model.joblib');binding_raw=z.read(prefix+'MODEL_BINDING.json');b=json.loads(binding_raw)
        if _sha(model)!=MODELS[target]:raise ValueError('SHADOW_MODEL_SHA_MISMATCH:'+target)
        if target!='protein':
            if _sha(binding_raw)!=BINDINGS[target] or b.get('schema')!='CORN_FINAL_REFIT_DEVELOPMENT_V2' or b.get('target')!=target or b.get('model_sha256')!=MODELS[target] or b.get('actual_estimator_fits')!=1 or b.get('training_source_sha256')!=TRAIN_SHA or b.get('fold_sha256')!=FOLD_SHA or b.get('auto_registered') is not False:raise ValueError('SHADOW_BINDING_MISMATCH:'+target)
            candidate=b['candidate'];ids=b['model_metadata']['training_ids'];metadata=b['model_metadata']
            channels=['nm_'+str(float(1100+2*i)) for i in range(700)]
            if b.get('training_ids_sha256')!=digest(ids) or metadata['candidate']!=candidate:raise ValueError('SHADOW_TRAIN_IDENTITY_MISMATCH')
        else:
            config=json.loads(z.read(prefix+'RUN_CONFIG.json'));selection=json.loads(z.read(prefix+'selection_seal.json'));deployment=json.loads(z.read(prefix+'deployment_seal.json'));receipt=json.loads(z.read(prefix+'DEPLOYED_CANDIDATE_RECEIPT.json'))
            for obj,key in ((config,'config_sha'),(selection,'selection_sha256'),(deployment,'deployment_sha256')):
                if obj[key]!=digest({k:v for k,v in obj.items() if k!=key}):raise ValueError('PROTEIN_SEAL_DRIFT')
            candidate=deployment['deployed_candidate'];ids=deployment['training_ids'];metadata=deployment['fitted_state'];channels=config['train_binding']['axis_channel_ids']
            if b['sha256']!=MODELS[target] or b['candidate_id']!=candidate['candidate_id'] or b['training_ids_sha']!=digest(ids) or b['selection_sha']!=selection['selection_sha256'] or deployment['selection_sha256']!=selection['selection_sha256'] or selection['training_ids']!=ids or config['train_binding']['cell']['train_ids']!=ids or config['train_binding']['cell']['validation_ids'] or deployment['outer_feedback_used'] is not False or receipt['status']!='VALID' or receipt['candidate']!=candidate:raise ValueError('PROTEIN_F0_BINDING_MISMATCH')
        return {'target':target,'model_bytes':model,'candidate':candidate,'training_ids':ids,'metadata':metadata,'channel_ids':channels,
                'model_sha256':MODELS[target],'binding':'HISTORIC_F0' if target=='protein' else 'FINAL_REFIT_DEVELOPMENT_V2'}

def _input(X,axis):
    import numpy as np
    a=np.asarray(axis);x=np.asarray(X)
    if x.dtype.kind not in 'fiu' or a.dtype.kind not in 'fiu' or x.shape!=(1,700) or a.shape!=(700,) or not np.isfinite(x).all() or not np.isfinite(a).all():raise ValueError('SHADOW_INPUT_SHAPE_OR_NUMERIC_INVALID')
    if not np.array_equal(a,np.arange(1100.,2500.,2.)):raise ValueError('SHADOW_AXIS_MISMATCH')
    if np.ptp(x[0])<1e-12:raise ValueError('SHADOW_CONSTANT_SPECTRUM')
    return x.astype(float,copy=False),a

def _identity(X, sample_id, asset, reference, reference_ids=None):
    """Compare to the pinned label-free training spectra and ordered IDs."""
    import numpy as np
    if reference_ids is None:
        from webapp.corn_applicability import training_spectra
        loaded,reference_ids=training_spectra()
        if not np.array_equal(loaded,reference):raise ValueError('TRAIN_REFERENCE_SPECTRA_MISMATCH')
    ids=list(reference_ids)
    if ids!=asset['training_ids'] or len(ids)!=len(reference) or len(set(ids))!=len(ids):raise ValueError('TRAIN_REFERENCE_IDENTITY_MISMATCH')
    matches=[ids[i] for i,row in enumerate(reference) if np.array_equal(row,X[0])]
    if sample_id in ids and sample_id in matches:status='TRAINING_SAMPLE_CONFIRMED'
    elif matches:status='EXACT_SPECTRAL_DUPLICATE_CONFIRMED'
    elif sample_id in ids:status='OVERLAP_UNKNOWN'
    else:status='NO_EXACT_MATCH_DETECTED'
    return {'status':status,'sample_id':sample_id,'exact_match_count':len(matches),
            'claimed_training_id_without_exact_match':bool(sample_id in ids and sample_id not in matches),
            'physical_overlap':'TRAINING_REPLAY' if matches else 'UNKNOWN',
            'sample_id_provenance':'USER_SUPPLIED_NOT_INDEPENDENTLY_AUTHENTICATED',
            'note':'ID and exact spectrum establish record overlap, not physical identity; no match does not prove non-membership.'}

def predict_shadow(target,X,axis,target_archive,protein_archive,*,allow_shadow=False,sample_id=None):
    if allow_shadow is not True:raise ValueError('EXPLICIT_SHADOW_AUTHORIZATION_REQUIRED')
    X,axis=_input(X,axis)
    base={'target':target,'status':'ABSTAIN','scope':'DEVELOPMENT_ONLY_NONBLIND',
          'modeler_allowed':False,'model_predict_called':False,'sample_identity':{'status':'OVERLAP_UNKNOWN','sample_id':sample_id},
          'ood':{'status':'NOT_RUN'},'clinical_or_deployment_use':'PROHIBITED'}
    try:
        from webapp.corn_applicability import training_spectra,screen,output_screen
        reference,reference_ids=training_spectra()
        from webapp.corn_axis import CSV_SHA
        ood=screen(X,reference=reference,reference_metadata={'reference':'64_APPROVED_M5_DEVELOPMENT_TRAIN','source_sha256':CSV_SHA})
        base['ood']=ood
        from .critic import check_shadow
        check_shadow(base)
    except Exception as exc:
        partial=base['ood'] if base['ood'].get('status')!='NOT_RUN' else None
        base['ood']={'status':'CHECK_ERROR','error_class':type(exc).__name__,'reason':str(exc)[:200],'partial_receipt':partial}
        base['reason']='OOD_CHECK_ERROR';return base
    if ood.get('status')!='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS':
        base['reason']='STATISTICAL_OUT_OF_DOMAIN';return base
    try:asset=inspect_asset(target,target_archive,protein_archive)
    except Exception as exc:
        base['reason']='MODEL_ASSET_CHECK_ERROR';base['model_error']={'error_class':type(exc).__name__,'reason':str(exc)[:200]};return base
    try:identity=_identity(X,sample_id,asset,reference,reference_ids)
    except Exception as exc:
        base['reason']='TRAIN_IDENTITY_CHECK_ERROR';base['identity_error']={'error_class':type(exc).__name__,'reason':str(exc)[:200]};return base
    base['sample_identity']=identity
    if identity['claimed_training_id_without_exact_match']:
        base['reason']='TRAINING_ID_SPECTRUM_MISMATCH';return base
    base['modeler_allowed']=True
    try:
        # Never deserialize untrusted bytes; even these pinned bytes require the approved runtime.
        from webapp.reviewed_handoff import require_approved_runtime
        from webapp.common import boot_engine
        require_approved_runtime();boot_engine()
        from study_runtime.baselines import RegisteredBaselineRegressor
        import joblib
        import numpy as np
        model=joblib.load(io.BytesIO(asset['model_bytes']))
        if type(model) is not RegisteredBaselineRegressor or model.candidate!=asset['candidate'] or model.training_ids!=asset['training_ids'] or model.metadata()!=asset['metadata']:raise ValueError('SHADOW_MODEL_OBJECT_BINDING_MISMATCH')
        if not np.array_equal(np.asarray(model.axis,float),axis) or list(model.channel_ids)!=asset['channel_ids'] or len(asset['channel_ids'])!=700 or not all(hasattr(model,k) for k in ('prep','x_scaler','y_scaler','model')):raise ValueError('SHADOW_MODEL_PIPELINE_OR_AXIS_MISMATCH')
        base['model_predict_called']=True;values=np.asarray(model.predict(X),float).reshape(-1)
        if values.shape!=(1,) or not np.isfinite(values).all():raise ValueError('SHADOW_OUTPUT_INVALID')
    except Exception as exc:
        base['reason']='MODEL_EXECUTION_ERROR';base['model_error']={'error_class':type(exc).__name__,'reason':str(exc)[:200]};return base
    try:output_check=output_screen(values,target)
    except ValueError as exc:
        base['reason']='OUTPUT_SCREEN_REJECTED';base['output_screen']={'status':'REJECTED','reason':str(exc)};return base
    replay=identity['status'] in ('TRAINING_SAMPLE_CONFIRMED','EXACT_SPECTRAL_DUPLICATE_CONFIRMED')
    try:
        from .workflow import history_evidence
        from .scientific_evidence import explain_plsr,check_contribution,chemical_candidates
        history=history_evidence()
        intervals=[(b['lo_nm'],b['hi_nm']) for b in history['bands']]
        contribution=explain_plsr(model,X,axis,target,float(values[0]),intervals)
        contribution['critic_check']=check_contribution(contribution,float(values[0]),target)
        contribution['chemical_candidates']=chemical_candidates(contribution,history)
    except Exception as exc:
        contribution={'status':'UNSUPPORTED','reason':type(exc).__name__+':'+str(exc)[:200], 'no_new_fits':True}
    return {'target':target,'status':'TRAINING_REPLAY_ONLY' if replay else 'DEVELOPMENT_ONLY_SHADOW','scope':'DEVELOPMENT_ONLY_NONBLIND',
            'raw_prediction':float(values[0]),'model_sha256':asset['model_sha256'],'model_binding':asset['binding'],
            'candidate':asset['candidate'],'axis_nm':'1100–2498 step 2; 700 channels',
            'instrument':'USER_ASSERTION_NOT_VERIFIED','representation':'UNKNOWN','unit':'UNKNOWN','dry_wet_basis':'UNKNOWN',
            'validation_scope':'DEVELOPMENT_OUTER' if target=='protein' else 'INNER_OOF',
            'validation_not_independent':True,'output_screen':output_check,
            'contribution':contribution,'ood':ood,'sample_identity':identity,'modeler_allowed':True,'model_predict_called':True,
            'clinical_or_deployment_use':'PROHIBITED','preprocessing':'MODEL_EMBEDDED','new_fits':0}

def predict_reviewed(target,dataset_id,root):
    # Never route a shadow model into this path.
    from webapp import reviewed_corn,reviewed_handoff
    if target=='protein':return reviewed_handoff.predict_reviewed(dataset_id,root)
    if target not in MODELS:raise ValueError('UNKNOWN_MODEL_TARGET')
    return reviewed_corn.predict(target,dataset_id,root)
