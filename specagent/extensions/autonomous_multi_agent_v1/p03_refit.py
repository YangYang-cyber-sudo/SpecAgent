"""Explicitly authorized, pinned Córdoba baseline refits. No held-out labels."""
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import joblib,numpy as np
V4_SHA='7F6213AD9623B03463C766C48E00932953D05EBA944406F090D2B5D4F2E7A63E'
BASE={'Moisture':{'preprocessing':'SG0_SNV','model':'SVR_RBF','params':{'C':1.0,'gamma':'scale','epsilon':0.05}},'Protein_RAW':{'preprocessing':'SG0','model':'PLSR','params':{'n_components':10}}}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest().upper()

def prepare_v4(path,code):
    if sha(path)!=V4_SHA:raise ValueError('V4_RESULT_ARCHIVE_MISMATCH')
    code=Path(code)
    with zipfile.ZipFile(path) as z:
        mapping={'maize_v4.py':'logs/code/maize_v4.py','v4_preprocessing.py':'logs/code/v4_preprocessing.py','representation_sensitivity.py':'logs/code/representation_sensitivity.py','maize_v2/cordoba_models.py':'logs/code/cordoba_models.py','maize_v2/preprocess.py':'logs/code/preprocess.py'}
        for local,member in mapping.items():
            if hashlib.sha256((code/local).read_bytes()).digest()!=hashlib.sha256(z.read(member)).digest():raise ValueError('V4_SOURCE_MISMATCH:'+local)
        c=json.loads(z.read('run_001/BASELINE_COMPARISON.json'))['targets']
        for t in BASE:
            if c[t]['baseline_configuration']!=BASE[t] or c[t]['baseline']['n']!=98:raise ValueError('BASELINE_BINDING_MISMATCH:'+t)
    sys.path.insert(0,str(code.resolve()))
    import maize_v4 as v4
    return v4,{t:c[t]['baseline'] for t in BASE}

def run(v2_zip,v4_zip,v4_code,run_dir,source_csv,out,authorized=False):
    if authorized is not True:raise ValueError('TWO_REFITS_NOT_AUTHORIZED')
    out=Path(out);run_dir=Path(run_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):raise ValueError('OUTPUT_MUST_BE_NEW_OR_EMPTY')
    if out.resolve()==run_dir.resolve() or run_dir.resolve() in out.resolve().parents:raise ValueError('OUTPUT_INSIDE_HISTORY_DENIED')
    v4,metrics=prepare_v4(v4_zip,v4_code);v4.legacy.verified_inputs(v2_zip,run_dir)
    raw=np.load(run_dir/'V0_RAW.npy',mmap_mode='r',allow_pickle=False)
    if raw.shape!=(141,700):raise ValueError('TRAIN_SPECTRAL_SHAPE')
    data={}
    for target in BASE:
        sp,_=v4.legacy.split_and_folds(run_dir,target);rows=v4.labels_raw(source_csv,sp['train'],target);X=np.asarray(raw[sp['train']],float)
        bind=({k:(sid,100*y/(100-y)) for k,(sid,y) in rows.items()} if target=='Moisture' else rows)
        v4.legacy.validate_training_binding(target,run_dir,sp,X,bind)
        data[target]=(sp,X,rows)
    out.mkdir(parents=True,exist_ok=True);ledger=out/'fit_ledger.jsonl';count=0;artifacts=[]
    try:
        for target in BASE:
            sp,X,rows=data[target];ids=[rows[i][0] for i in sp['train']];y=np.array([rows[i][1] for i in sp['train']],float)
            ev={'target':target,'status':'STARTED','phase':'P03_FINAL_REFIT','candidate':BASE[target],'training_indices':sp['train'],'n_train':len(ids)}
            v4._write_event(ledger,ev);count+=1
            if count>2:raise ValueError('REFIT_BUDGET_EXCEEDED')
            try:
                estimator=v4.estimator(BASE[target]);estimator.fit(X,y)
            except BaseException as e:v4._write_event(ledger,dict(ev,status='FAILED',error_class=type(e).__name__));raise
            ref_path=out/(target+'_training_spectra.npy')
            np.save(ref_path,np.asarray(X,dtype='<f8'),allow_pickle=False)
            ref_sha=sha(ref_path)
            prep_path=out/(target+'_preprocessing.joblib')
            joblib.dump({'preprocessing':estimator.named_steps['preprocessing'],'scale':estimator.named_steps['scale']},prep_path,compress=3)
            prep_sha=sha(prep_path)
            path=out/(target+'_baseline_final.joblib')
            obj={'schema':'P03_CORDOBA_BASELINE_FINAL_V1','status':'RESEARCH_PREVIEW_UNVALIDATED_NOT_DEPLOYMENT','target':target,'candidate':BASE[target],'pipeline':estimator,'preprocessing_sha256':prep_sha,'training_spectra_sha256':ref_sha,'training_indices':sp['train'],'training_sample_ids':ids,'source_v4_sha256':V4_SHA,'source_v2_sha256':v4.legacy.SOURCE_ZIP_SHA256,'baseline_development_oof_metrics':metrics[target],'representation':'AS_STORED_PROBABLE_ABSORBANCE_LIKE_NOT_VERIFIED','unit':'PERCENT','basis':'WET_AS_IS' if target=='Moisture' else 'UNKNOWN'}
            joblib.dump(obj,path,compress=3);model_sha=sha(path);id_sha=hashlib.sha256(json.dumps(ids,separators=(',',':'),ensure_ascii=False).encode()).hexdigest().upper()
            v4._write_event(ledger,dict(ev,status='COMPLETE',model_sha256=model_sha));artifacts.append({'target':target,'path':path.name,'model_sha256':model_sha,'training_sample_hash':id_sha,'training_sample_hash_scope':'ORDERED_IDS_JSON','training_spectra_path':ref_path.name,'training_spectra_sha256':ref_sha,'oof_metrics':metrics[target],'preprocessing_path':prep_path.name,'preprocessing_sha256':prep_sha,'deployment_status':'REQUIRES_REVIEW'})
        (out/'P03_REFIT_RESULT.json').write_text(json.dumps({'scope':'DEVELOPMENT_ONLY_NOT_REGISTERED','actual_fit_calls':count,'old_outer_test_labels_parsed':0,'artifacts':artifacts},indent=2)+'\n',encoding='utf-8');(out/'COMPLETE').touch(exist_ok=False)
    except BaseException as exc:
        (out/'FAILED.json').write_text(json.dumps({'fit_calls_started':count,'error_class':type(exc).__name__,'no_auto_retry':True},indent=2),encoding='utf-8');raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--v2-zip',required=True);p.add_argument('--v4-zip',required=True);p.add_argument('--v4-code-dir',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--source-csv',required=True);p.add_argument('--out',required=True);p.add_argument('--allow-two-refits',action='store_true');a=p.parse_args()
    run(a.v2_zip,a.v4_zip,a.v4_code_dir,a.run_dir,a.source_csv,a.out,a.allow_two_refits)
if __name__=='__main__':main()
