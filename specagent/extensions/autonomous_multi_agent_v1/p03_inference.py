"""Córdoba restricted research preview. No fitting; formal deployment is separate."""
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
from .p03_refit import BASE,V4_SHA,sha

REP='PROBABLE_ABSORBANCE_LIKE_AS_STORED_NOT_VERIFIED'
AXIS=np.arange(1100.,2500.,2.)

def sample_hash(x):return hashlib.sha256(np.asarray(x,dtype='<f8').reshape(-1).tobytes()).hexdigest().upper()

def _path(root,rel):
    root=Path(root).resolve();p=(root/rel).resolve()
    if root not in p.parents or not p.is_file():raise ValueError('ASSET_PATH_INVALID')
    return p

def _prepare_model_code():
    code=Path(__file__).resolve().parents[2]/'p03_v4_code'
    expected={'v4_preprocessing.py':'A057AE632DACCAD331190D6185755C45576C7F13B2EA381BE638B68AC15FFEBA','maize_v2/preprocess.py':'4FB9385D98228503E6492663A4E5C9E92BA67EDB47D623A6132F68D5BCBAAEF6'}
    for name,digest in expected.items():
        if sha(code/name)!=digest:raise ValueError('PREPROCESSOR_SOURCE_DRIFT:'+name)
    for name,local in (('v4_preprocessing','v4_preprocessing.py'),('maize_v2','maize_v2/__init__.py'),('maize_v2.preprocess','maize_v2/preprocess.py')):
        existing=sys.modules.get(name)
        if existing is not None and Path(existing.__file__).resolve()!=(code/local).resolve():raise ValueError('PREPROCESSOR_MODULE_COLLISION:'+name)
    if str(code) not in sys.path:sys.path.insert(0,str(code))

def infer(target,X,axis,meta,registry,asset_root,mode='RESEARCH_PREVIEW',explain=True):
    """Only local reviewer-registered, hash-pinned assets; no caller-provided models."""
    result={'target':target,'status':'ABSTAIN','scope':'RESEARCH_PREVIEW_UNVALIDATED','model_predict_called':False,'new_fits':0}
    try:
        if mode!='RESEARCH_PREVIEW':raise ValueError('FORMAL_DEPLOYMENT_NOT_AUTHORIZED')
        if target not in BASE:raise ValueError('TARGET_UNAVAILABLE')
        X=np.asarray(X,dtype=float);axis=np.asarray(axis,dtype=float)
        if X.shape!=(1,700) or axis.shape!=(700,) or not np.isfinite(X).all() or not np.array_equal(axis,AXIS) or np.ptp(X[0])<=1e-12:raise ValueError('ABSTAIN_INPUT_INVALID')
        if (meta or {}).get('axis_unit')!='nm':raise ValueError('AXIS_UNIT_NOT_VERIFIED')
        records=registry.get('records',[]);selected=[a for a in records if a.get('target')==target and a.get('source_dataset')=='CORDOBA_141']
        if len(selected)!=1:raise ValueError('REGISTRY_TARGET_MISSING_OR_DUPLICATE')
        r=selected[0]
        if r.get('deployment_status')!='REVIEWED_RESEARCH_PREVIEW' or not r.get('reviewer') or r.get('independent_validation') is not False:raise ValueError('RESEARCH_REVIEW_REQUIRED')
        if r.get('representation')!=REP or r.get('configuration')!=BASE[target] or r.get('source_v4_sha256')!=V4_SHA:raise ValueError('REGISTRY_MODEL_CONTRACT_MISMATCH')
        if r.get('training_sample_count')!=98 or r.get('spectral_axis')!={'start_nm':1100,'end_nm':2498,'step_nm':2,'channels':700}:raise ValueError('REGISTRY_INPUT_CONTRACT_MISMATCH')
        receipt=_path(asset_root,r.get('refit_result_path',''))
        if len(r.get('refit_result_sha256',''))!=64 or sha(receipt)!=r['refit_result_sha256'].upper():raise ValueError('REFIT_RECEIPT_SHA_MISMATCH')
        info=json.loads(receipt.read_text(encoding='utf-8'))
        selected_artifacts=[x for x in info.get('artifacts',[]) if x.get('target')==target]
        if info.get('actual_fit_calls')!=2 or info.get('old_outer_test_labels_parsed')!=0 or not (receipt.parent/'COMPLETE').is_file() or len(selected_artifacts)!=1:raise ValueError('REFIT_RECEIPT_INVALID')
        artifact=selected_artifacts[0]
        for k in ('model_sha256','preprocessing_sha256','training_spectra_sha256','training_sample_hash'):
            if artifact.get(k)!=r.get(k):raise ValueError('REFIT_REGISTRY_MISMATCH:'+k)
        instrument=(meta or {}).get('instrument','UNKNOWN');representation=(meta or {}).get('representation','UNKNOWN')
        if instrument in ('M5','MP5','MP6'):raise ValueError('DECLARED_INSTRUMENT_INCOMPATIBLE')
        if representation not in ('UNKNOWN','AS_STORED',REP):raise ValueError('DECLARED_REPRESENTATION_INCOMPATIBLE')
        paths={}
        for kind in ('model','preprocessing','training_spectra'):
            expected=r.get(kind+'_sha256','');path=_path(asset_root,r.get(kind+'_path',''))
            if len(expected)!=64 or sha(path)!=expected.upper():raise ValueError(kind.upper()+'_SHA_MISMATCH')
            paths[kind]=path
        if paths['model']!=receipt.parent/artifact['path'] or paths['preprocessing']!=receipt.parent/artifact['preprocessing_path'] or paths['training_spectra']!=receipt.parent/artifact['training_spectra_path']:raise ValueError('ASSET_RECEIPT_PATH_MISMATCH')
        ref=np.load(paths['training_spectra'],allow_pickle=False)
        if ref.shape!=(98,700) or not np.isfinite(ref).all():raise ValueError('REFERENCE_SPECTRA_INVALID')
        from webapp.corn_applicability import screen
        ood=screen(X,reference=ref,reference_metadata={'reference':'CORDOBA_'+target+'_98_TRAINING_SPECTRA','source_sha256':r['training_spectra_sha256']});result['ood']=ood
        if ood['status']!='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS':raise ValueError('ABSTAIN_OOD')
        from webapp.reviewed_handoff import require_approved_runtime
        require_approved_runtime()
        _prepare_model_code()
        import joblib
        # Deserialization occurs only after explicit review and all three file hashes pass.
        obj=joblib.load(paths['model']);prep=joblib.load(paths['preprocessing'])
        if type(obj) is not dict or obj.get('schema')!='P03_CORDOBA_BASELINE_FINAL_V1' or obj.get('target')!=target or obj.get('candidate')!=BASE[target] or obj.get('source_v4_sha256')!=V4_SHA or obj.get('preprocessing_sha256')!=r['preprocessing_sha256'] or obj.get('training_spectra_sha256')!=r['training_spectra_sha256']:raise ValueError('MODEL_OBJECT_BINDING_MISMATCH')
        pipe=obj['pipeline'];steps=pipe.named_steps
        if joblib.hash(prep['preprocessing'])!=joblib.hash(steps['preprocessing']) or joblib.hash(prep['scale'])!=joblib.hash(steps['scale']):raise ValueError('EMBEDDED_PREPROCESSING_MISMATCH')
        def model_space(a):return steps['scale'].transform(steps['preprocessing'].transform(a))
        ood=screen(X,reference=ref,reference_metadata={'reference':'CORDOBA_'+target+'_98_TRAINING_SPECTRA','source_sha256':r['training_spectra_sha256']},preprocessed_pair=(model_space(ref),model_space(X)));result['ood']=ood
        if ood['status']!='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS':raise ValueError('ABSTAIN_OOD')
        result['primary_predict_calls']=1
        value=np.asarray(pipe.predict(X),float).reshape(-1)
        if value.shape!=(1,) or not np.isfinite(value).all():raise ValueError('MODEL_OUTPUT_INVALID')
        result['model_predict_called']=True
        if value[0]<0 or (r.get('unit')=='PERCENT' and value[0]>100):raise ValueError('MODEL_OUTPUT_INVALID')
        result.update(status='RESEARCH_PREVIEW_UNVALIDATED',model_predict_called=True,prediction=float(value[0]),model_sha256=r['model_sha256'],preprocessing_sha256=r['preprocessing_sha256'],sample_sha256=sample_hash(X),axis_sha256=sample_hash(axis),source_profile='PROFILE_COMPATIBLE_CANDIDATE',physical_source_authenticated=False,representation=REP,unit=r.get('unit','UNKNOWN'),basis=r.get('dry_wet_basis','UNKNOWN'),validation_scope='DEVELOPMENT_OOF',confidence='UNKNOWN_OOD_HEURISTIC_ONLY',candidate=BASE[target])
        if explain:
            result['contribution']=contribution(pipe,X,ref,axis,target,float(value[0]))
            result['contribution_predict_calls']=len(result['contribution']['windows']) if target=='Moisture' else 0
    except Exception as e:
        result['status']='ABSTAIN';result.pop('prediction',None);result.pop('contribution',None);result['reason']=str(e)[:200] or type(e).__name__;result['error_class']=type(e).__name__
    return result

def contribution(pipe,X,ref,axis,target,prediction):
    if target=='Moisture':
        # Perturb raw windows toward the fixed training mean; the transformed samples may be OOD.
        background=np.mean(ref,axis=0);windows=[]
        for lo in range(1100,2500,50):
            mask=(axis>=lo)&(axis<lo+50)
            if not mask.any():continue
            x=X.copy();x[0,mask]=background[mask];value=float(np.asarray(pipe.predict(x)).reshape(-1)[0])
            if not math.isfinite(value):raise ValueError('PERTURBATION_NONFINITE')
            windows.append({'lo_nm':lo,'hi_nm_exclusive':min(lo+50,2500),'delta_prediction_original_minus_perturbed':prediction-value})
        return {'method':'RAW_WINDOW_REPLACE_WITH_TRAINING_MEAN','windows':windows,'reference':'98_TRAINING_SPECTRA_MEAN','limitation':'Perturbations may be out of distribution; model dependence, not chemical causation.','new_fits':0}
    if target=='Protein_RAW':
        pls=pipe.named_steps['model'];z=pipe.named_steps['scale'].transform(pipe.named_steps['preprocessing'].transform(X));coef=np.asarray(pls.coef_,float).reshape(-1);center=np.asarray(pls._x_mean,float).reshape(-1);local=(z.reshape(-1)-center)*coef
        intercept=float(np.asarray(getattr(pls,'intercept_',pls._y_mean)).reshape(-1)[0]);reconstructed=intercept+float(local.sum())
        if coef.shape!=(700,) or not math.isclose(reconstructed,prediction,rel_tol=1e-8,abs_tol=1e-8):raise ValueError('PLSR_CONTRIBUTION_RECONSTRUCTION_FAILED')
        w=np.asarray(pls.x_weights_,float);t=np.asarray(pls.x_scores_,float);q=np.asarray(pls.y_loadings_,float);ss=(t*t).sum(axis=0)*(q*q).sum(axis=0);den=float(ss.sum());norm=(w*w).sum(axis=0)
        if den<=0 or np.any(norm<=0):raise ValueError('PLSR_VIP_UNDEFINED')
        vip=np.sqrt(w.shape[0]*((w*w/norm)@ss)/den)
        return {'method':'PLSR_VIP_AND_SCALED_FEATURE_ADDITIVE_COEFFICIENTS','vip':vip.tolist(),'standardized_coefficients':coef.tolist(),'local_contributions':local.tolist(),'intercept':intercept,'reconstructed_prediction':reconstructed,'limitation':'Transformed-feature association, not unique chemical assignment or causation.','new_fits':0}
    raise ValueError('CONTRIBUTION_UNSUPPORTED')

def render(result,axis,out):
    """Render only calculations recorded by this prediction; save a provenance sidecar."""
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if result.get('status')!='RESEARCH_PREVIEW_UNVALIDATED' or not result.get('model_predict_called'):raise ValueError('PREVIEW_NOT_ACCEPTED')
    obj=result.get('contribution',{});target=result['target'];out=Path(out);out.mkdir(parents=True,exist_ok=True);series=[]
    if target=='Moisture':
        windows=obj['windows'];series=[('local_window_contribution',[(w['lo_nm']+w['hi_nm_exclusive'])/2 for w in windows],[w['delta_prediction_original_minus_perturbed'] for w in windows],'Window perturbation delta')]
    elif target=='Protein_RAW':
        series=[('vip',axis,obj['vip'],'PLSR VIP'),('standardized_coefficients',axis,obj['standardized_coefficients'],'Standardized-feature coefficient'),('local_contribution',axis,obj['local_contributions'],'Local additive contribution')]
    else:raise ValueError('TARGET_UNAVAILABLE')
    files=[]
    for name,x,y,label in series:
        fig,ax=plt.subplots(figsize=(6.4,3.2));ax.plot(x,y,color='#008CA4',lw=1.0);ax.axhline(0,color='gray',lw=.5);ax.set_xlabel('Wavelength (nm)');ax.set_ylabel(label);ax.set_title(target+' | research preview; not causal',fontsize=9);fig.tight_layout()
        for ext in ('png','svg'):
            p=out/(target+'_'+name+'.'+ext);fig.savefig(p,dpi=300,bbox_inches='tight');files.append({'path':p.name,'sha256':sha(p),'kind':name})
        plt.close(fig)
    return {'target':target,'model_sha256':result['model_sha256'],'preprocessing_sha256':result['preprocessing_sha256'],'sample_sha256':result['sample_sha256'],'wavelength_axis_sha256':result['axis_sha256'],'axis_nm':{'start':1100,'end':2498,'step':2},'calculation_method':obj['method'],'evidence_scope':'RESEARCH_PREVIEW_UNVALIDATED_NOT_CAUSAL','files':files}
