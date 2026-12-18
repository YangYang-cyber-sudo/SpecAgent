"""M5 research-only technical replay; original formal prediction gates unchanged."""
import argparse,csv,hashlib,json,math,sys
from pathlib import Path
import numpy as np
from extensions.autonomous_multi_agent_v1 import m5_candidate
from .common import ROOT,sha,write
# FIG7_FIX: load the matplotlib C extensions before the model, otherwise importing them later
# triggers an access violation (0xC0000005) in this environment.
import matplotlib;matplotlib.use('Agg')

EVIDENCE='M5_LITERATURE_EVIDENCE_APPENDIX.md'
EXPECTED_AXIS=np.arange(1100.,2500.,2.)

def _plot(out,axis,values,stem,ylabel,title):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .auto_analysis import _save
    with (out/(stem+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(['wavelength_nm','value']);w.writerows(zip(axis.tolist(),values.tolist()))
    fig,ax=plt.subplots(figsize=(6.4,3.4));ax.plot(axis,values,lw=1,color='#553490')
    if stem=='standardized_coefficients':ax.axhline(0,color='grey',lw=.6)
    ax.set(xlabel='Wavelength (nm)',ylabel=ylabel,title=title);_save(fig,out/stem)

def run_preview(raw,outdir):
    out=Path(outdir);out.mkdir(parents=True,exist_ok=False)
    (out/'INPUT.csv').write_bytes(raw)
    result={'schema':'M5_RESEARCH_PREVIEW_V1','status':'ABSTAIN','target':'Moisture',
            'prediction':None,'unit':'PERCENT','unit_status':'LITERATURE_SUPPORTED',
            'basis':'DRY_BASIS','basis_status':'USER_DECLARED_NOT_INDEPENDENTLY_VERIFIED',
            'source_dataset_basis_evidence':'NOT_ESTABLISHED','conversion_applied':False,
            'spectral_representation':'ABSORBANCE_LOG1_OVER_R',
            'representation_status':'LITERATURE_SUPPORTED_NOT_MANUFACTURER_VERIFIED',
            'scope':'RESEARCH_PREVIEW_UNVALIDATED','independent_validation':False,'deployment_approved':False,
            'llm_calls':0,'new_fits':0,'labels_read':0,'model_predict_called':False,
            'input_sha256':hashlib.sha256(raw).hexdigest().upper(),'python_version':sys.version,
            'evidence_appendix_sha256':sha(ROOT/EVIDENCE)}
    try:
        # Training-compatible source must be supported by the existing verified historical manifest.
        inp=m5_candidate.validate_input(raw,'nm','UNKNOWN',source_declaration='PUBLIC')
        source=inp['source_evidence']
        if source.get('evidence')!='FROZEN_CARGILL_M5_HISTORICAL_MANIFEST':
            raise ValueError('INPUT_REPRESENTATION_COMPATIBILITY_NOT_PROVEN')
        if not np.array_equal(inp['axis'],EXPECTED_AXIS):raise ValueError('AXIS_MISMATCH')
        pinned_assets=m5_candidate.assets()
        config=json.loads(pinned_assets['MODEL_CANDIDATE.json'].read_text(encoding='utf8'))
        training_ids=config.get('training_ids')
        if not isinstance(training_ids,list) or len(training_ids)!=64 or len(set(training_ids))!=64:
            raise ValueError('TRAINING_IDENTITY_EVIDENCE_INVALID')
        if inp['sample_id']=='CORN_P07' and inp['sample_id'] in training_ids:
            raise ValueError('P07_FOUND_IN_TRAINING_SET')
        result.update(sample_id=inp['sample_id'],sample_scope=source.get('scope','UNKNOWN'),
                      input_spectrum_sha256=inp['spectrum_sha256'],source_evidence=source,
                      in_training_set=inp['sample_id'] in training_ids)
        # Existing adapter performs its original OOD, environment, model and preprocessing hash gates.
        pred=m5_candidate.predict_moisture(raw,'nm','UNKNOWN',inp['X'],inp['axis'],'PUBLIC')
        result['model_predict_called']=pred.get('model_predict_called',False)
        result['ood']=pred.get('ood',{'status':'NOT_RUN'})
        if pred.get('status')!='RESEARCH_CANDIDATE_PREDICTION':raise ValueError(pred.get('reason','MODEL_ABSTAIN'))
        review=m5_candidate.review(raw,'nm','UNKNOWN',pred,'PUBLIC');result['review']=review
        if review.get('accepted') is not True:raise ValueError('CANDIDATE_REVIEW_REJECTED')
        value=pred.get('prediction')
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError('PREDICTION_NONFINITE')
        paths=m5_candidate.assets();model=m5_candidate.load_candidate(paths)
        smooth=np.asarray(model._preprocess(inp['X'],training=False),float).reshape(-1)
        coeff=np.asarray(model.estimator.coef_,float).reshape(-1)
        if smooth.shape!=(700,) or coeff.shape!=(700,) or not np.isfinite(smooth).all() or not np.isfinite(coeff).all():raise ValueError('MODEL_COEFFICIENT_OR_PREPROCESSING_INVALID')
        axis=inp['axis'];signal=inp['X'].reshape(-1)
        _plot(out,axis,signal,'raw_spectrum','Stored signal (literature-supported absorbance)','Original spectrum')
        _plot(out,axis,smooth,'sg0_spectrum','SG0 signal','SG0 (11, 2, derivative 0)')
        _plot(out,axis,coeff,'standardized_coefficients','PLSR coefficient, standardized feature and target','PLSR model coefficients — not causal')
        result.update(status='RESEARCH_PREVIEW_UNVALIDATED',prediction=float(value),
                      model_sha256=sha(paths['moisture_candidate.joblib']),
                      model_preprocessor_sha256=sha(paths['final_model.py']),
                      assets_sha256={name:sha(path) for name,path in paths.items()},
                      preprocessing=pred['preprocessing'],coefficient_scope='STANDARDIZED_MODEL_COEFFICIENT_NOT_CAUSAL',
                      warning='Dry basis is user-declared; the source dataset basis is not independently verified. No conversion was applied.')
    except Exception as exc:
        result.update(status='ABSTAIN',prediction=None,reason=str(exc)[:240] or type(exc).__name__,error_class=type(exc).__name__)
        # If any post-prediction step fails, hide the unreviewed prediction and derived plots.
        for stem in ('raw_spectrum','sg0_spectrum','standardized_coefficients'):
            for ext in ('csv','png','svg','pdf'):
                path=out/(stem+'.'+ext)
                if path.is_file():path.unlink()
    write(out/'PREDICTION_RECORD.json',result)
    (out/'REPORT.md').write_text(report_text(result),encoding='utf8')
    manifest={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='SHA256_MANIFEST.json'}
    write(out/'SHA256_MANIFEST.json',manifest)
    return result

def report_text(result):
    lines=['# M5 Moisture — Research Preview','','Status: '+result['status'],
           'Moisture estimate: '+(str(result['prediction'])+'%' if result['prediction'] is not None else 'ABSTAIN'),
           'Basis: DRY_BASIS (user-declared; source basis not independently verified).',
           'No dry/wet conversion was performed.',
           'Representation: literature-supported log(1/R), not manufacturer verified.',
           'Scope: RESEARCH_PREVIEW_UNVALIDATED; no independent validation or deployment approval.',
           'Model predict called: '+str(result['model_predict_called']), 'New model fits: 0; labels read: 0.',
           'Sample: '+str(result.get('sample_id','UNKNOWN'))+'; scope: '+str(result.get('sample_scope','UNKNOWN'))+'; no new independent blind-test claim.',
           'Input SHA256: '+result['input_sha256'], 'Model SHA256: '+str(result.get('model_sha256','NOT_LOADED')),
           'Preprocessor SHA256: '+str(result.get('model_preprocessor_sha256','NOT_LOADED')),
           'Original model OOD screen: '+str(result.get('ood',{}).get('status','NOT_RUN')),
           'Model preprocessing: SG0 (11, 2, delta 2 nm), StandardScaler, PLSR(20), inverse target scaling.',
           'PLSR standardized coefficients are model associations, not chemical causation.',
           'Failure reason: '+str(result.get('reason','NONE')),'Evidence: '+EVIDENCE]
    if result['status']=='RESEARCH_PREVIEW_UNVALIDATED':
        lines += ['', 'Figures: [raw spectrum](raw_spectrum.png), [SG0](sg0_spectrum.png), [standardized coefficients](standardized_coefficients.png).']
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(json.dumps(run_preview(Path(a.input).read_bytes(),a.output),ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
