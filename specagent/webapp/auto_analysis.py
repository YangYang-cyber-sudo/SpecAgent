"""Evidence-bound plots for one inspection or verified Corn INNER receipts. No fitting."""
import csv,hashlib,json,math,os,uuid
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT,read,write,sha,within,digest
from .intake import load_dataset
from .nir_inspect import view

plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':9,'axes.spines.top':False,'axes.spines.right':False})

def _save(fig,path):
    fig.tight_layout()
    for ext in ('png','svg','pdf'):fig.savefig(str(path)+'.'+ext,dpi=300,bbox_inches='tight')
    plt.close(fig)

def _metrics(rows):
    y=np.asarray([float(r['y_true']) for r in rows]);p=np.asarray([float(r['y_pred']) for r in rows])
    if len(y)<2 or not np.isfinite(y).all() or not np.isfinite(p).all():raise ValueError('INVALID_VALIDATION_PREDICTIONS')
    d=p-y;s=float(np.sum((y-y.mean())**2))
    return dict(n=len(y),RMSE=float(np.sqrt(np.mean(d*d))),MAE=float(np.mean(np.abs(d))),R2=float(1-np.sum(d*d)/s) if s>0 else None)

def _csv(path,rows,fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def _predplots(out,receipt,rows,scope='INNER'):
    metrics=_metrics(rows)
    for name in ('RMSE','MAE','R2'):
        v=receipt['inner_metrics'].get(name)
        if v is None or metrics[name] is None or abs(v-metrics[name])>1e-8:raise ValueError('RECEIPT_METRIC_MISMATCH')
    name=receipt['receipt_id'][:12].lower();unit=receipt.get('unit','SOURCE_NATIVE_REFERENCE_VALUE');target=receipt['target']
    _csv(out/(name+'_predictions.csv'),rows,['sample_id','physical_id','inner_fold','y_true','y_pred'])
    y=np.array([r['y_true'] for r in rows]);p=np.array([r['y_pred'] for r in rows]);lo=min(y.min(),p.min());hi=max(y.max(),p.max())
    f,ax=plt.subplots(figsize=(5,4));ax.scatter(y,p,s=20,color='#187f91',alpha=.8);ax.plot([lo,hi],[lo,hi],color='#435467',lw=1,ls='--');ax.set(xlabel='Reference ('+unit+')',ylabel='Prediction ('+unit+')',title=target+' | '+scope+' validation');ax.text(.03,.97,'n=%s  RMSE=%.4f\nMAE=%.4f  R²=%.4f'%(metrics['n'],metrics['RMSE'],metrics['MAE'],metrics['R2']),transform=ax.transAxes,va='top');_save(f,out/(name+'_predicted'))
    f,ax=plt.subplots(figsize=(5,4));ax.scatter(y,p-y,s=20,color='#187f91',alpha=.8);ax.axhline(0,color='#435467',lw=1,ls='--');ax.set(xlabel='Reference ('+unit+')',ylabel='Prediction − reference ('+unit+')',title=target+' | '+scope+' residuals');_save(f,out/(name+'_residual'))
    return dict(receipt_id=receipt['receipt_id'],target=target,scope=scope,metrics=metrics,source='science/evaluations/'+receipt['receipt_id']+'/inner_predictions.json',figures=[name+'_predicted',name+'_residual'],table=name+'_predictions.csv')

def plsr_coefficients(model,axis):
    # Coefficients refer to the preprocessing output, not raw-absorbance causality.
    from .common import boot_engine
    boot_engine()
    from study_runtime.baselines import RegisteredBaselineRegressor
    if type(model) is not RegisteredBaselineRegressor or model.candidate.get('model')!='PLSR':raise ValueError('PLSR_FITTED_MODEL_REQUIRED')
    if model.candidate.get('feature',{}).get('kind')!='NONE' or not np.array_equal(np.asarray(model.axis),np.asarray(axis)):raise ValueError('PLSR_FEATURE_AXIS_MISMATCH')
    coeff=np.asarray(model.model.coef_,float).reshape(-1);scale=np.asarray(model.x_scaler.scale_,float);ys=float(model.y_scaler.scale_[0])
    if coeff.size!=len(axis) or scale.size!=len(axis) or not np.isfinite(coeff).all() or not np.isfinite(scale).all() or (scale<=0).any():raise ValueError('PLSR_COEFFICIENT_SHAPE')
    return coeff*ys/scale

def plsr_vip(model,axis):
    # Scores, y loadings and weights are all on the fitted standardized PLS scale.
    plsr_coefficients(model,axis)
    t=np.asarray(model.model.x_scores_,float);w=np.asarray(model.model.x_weights_,float);q=np.asarray(model.model.y_loadings_,float)
    if t.ndim!=2 or w.ndim!=2 or q.ndim!=2 or t.shape[1]!=w.shape[1] or q.shape[1]!=w.shape[1] or w.shape[0]!=len(axis):raise ValueError('VIP_MODEL_SHAPE')
    ss=(t*t).sum(axis=0)*(q*q).sum(axis=0);norm=(w*w).sum(axis=0)
    if not np.isfinite(ss).all() or not np.isfinite(norm).all() or np.any(norm<=0) or ss.sum()<=0:raise ValueError('VIP_DEGENERATE')
    return np.sqrt(len(axis)*((w*w/norm)@ss)/ss.sum())

def band_contributions(model,axis,target):
    from .corn_science import literature
    vip=plsr_vip(model,axis);coeff=plsr_coefficients(model,axis);axis=np.asarray(axis,float);book=literature();sources={s['source_id']:s for s in book['sources']};out=[]
    for band in book['bands']:
        if band['target']!=target:continue
        for low,high in band['intervals_nm']:
            mask=(axis>=low)&(axis<=high)
            if not mask.any():continue
            out.append(dict(target=target,interval_nm=[low,high],candidate_hypothesis=band['interpretation'],sources=[sources[s] for s in band['source_ids']],mean_vip=float(vip[mask].mean()),mean_absolute_coefficient=float(np.abs(coeff[mask]).mean()),model_scope='FULL_DEVELOPMENT_REFIT',ablation='NOT_RUN',fold_stability='NOT_RUN',evidence_strength='LITERATURE_HYPOTHESIS_AND_MODEL_ASSOCIATION_ONLY',limitation='Overlap and correlation prevent molecular attribution; VIP is not causal.'))
    return out

def plsr_coefficient_figure(model,axis,out,unit='UNKNOWN',stem='plsr_coefficients',target=''):
    # The caller must obtain the model through the reviewed sealed-model path.
    coeff=plsr_coefficients(model,axis);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if stem not in ('plsr_coefficients','moisture_coefficients','oil_coefficients','starch_coefficients'):raise ValueError('COEFFICIENT_FIGURE_ID')
    _csv(out/(stem+'.csv'),[dict(coordinate=float(a),coefficient=float(c)) for a,c in zip(axis,coeff)],['coordinate','coefficient'])
    f,ax=plt.subplots(figsize=(6,4));ax.plot(axis,coeff,color='#187f91',lw=1);ax.axhline(0,color='#435467',lw=.8,ls='--')
    ax.set(xlabel='Wavelength (nm)' if unit=='nm' else 'Channel coordinate (unit unverified)',ylabel='Coefficient in preprocessed units',title=(target+' | ' if target else '')+'PLSR coefficients | fitted model');_save(f,out/stem)
    vip=plsr_vip(model,axis);_csv(out/(stem+'_vip.csv'),[dict(coordinate=float(a),vip=float(c)) for a,c in zip(axis,vip)],['coordinate','vip'])
    f,ax=plt.subplots(figsize=(6,4));ax.plot(axis,vip,color='#654c94',lw=1);ax.axhline(1,color='#435467',lw=.8,ls='--');ax.set(xlabel='Wavelength (nm)' if unit=='nm' else 'Channel coordinate (unit unverified)',ylabel='VIP (dimensionless)',title=(target+' | ' if target else '')+'PLSR VIP | fitted model');_save(f,out/(stem+'_vip'))
    return dict(method='PLSR_COEFFICIENT_Y_RESCALED_X_PREPROCESSING_OUTPUT',source=stem+'.csv',limitation='Statistical association, not unique chemical identification.')

def receipt_figures(run,out):
    from .corn_science import receipts,pairs
    out=Path(out);out.mkdir(parents=True,exist_ok=True);records=receipts(run);result=[]
    for r in records:
        if r['status']!='VALID':continue
        rows=read(run/'science/evaluations'/r['receipt_id']/'inner_predictions.json');result.append(_predplots(out,r,rows))
    byid={r['receipt_id']:r for r in records};paired=[]
    for pair in pairs(run):
        c,t=byid[pair['control']],byid[pair['treatment']]
        if c['status']!='VALID' or t['status']!='VALID' or c['candidate']!=t['candidate'] or c['target']!=t['target'] or c['split_sha256']!=t['split_sha256'] or c['ablation'] is not None or t['ablation'] is None:raise ValueError('PAIR_IDENTITY_MISMATCH')
        cr=read(run/'science/evaluations'/c['receipt_id']/'inner_predictions.json');tr=read(run/'science/evaluations'/t['receipt_id']/'inner_predictions.json')
        left={(r['sample_id'],r['inner_fold']):r['y_true'] for r in cr};right={(r['sample_id'],r['inner_fold']):r['y_true'] for r in tr}
        if len(left)!=len(cr) or left!=right or len(right)!=len(tr):raise ValueError('PAIR_SAMPLE_MISMATCH')
        folds=[dict(fold=i,full_rmse=x['RMSE'],masked_rmse=y['RMSE'],delta_rmse=y['RMSE']-x['RMSE']) for i,(x,y) in enumerate(zip(c['fold_metrics'],t['fold_metrics']))]
        if len(folds)!=3 or any(abs(row['delta_rmse']-g)>1e-8 for row,g in zip(folds,pair['effect']['paired_masking_losses'])):raise ValueError('PAIR_METRIC_MISMATCH')
        name='ablation_'+pair['request_id'][:12].lower();_csv(out/(name+'.csv'),folds,['fold','full_rmse','masked_rmse','delta_rmse'])
        f,ax=plt.subplots(figsize=(5,4));x=np.arange(len(folds));ax.plot(x,[r['full_rmse'] for r in folds],'o-',label='Full spectrum');ax.plot(x,[r['masked_rmse'] for r in folds],'o-',label='Masked channels');ax.set(xlabel='INNER fold',ylabel='RMSE ('+c['unit']+')',title=c['target']+' | '+t['ablation']['band_id']);ax.set_xticks(x);ax.legend(frameon=False);_save(f,out/name)
        paired.append(dict(figure=name,table=name+'.csv',control=c['receipt_id'],treatment=t['receipt_id'],ablation=t['ablation'],folds=folds,pooled_gain=t['inner_metrics']['RMSE']-c['inner_metrics']['RMSE'],scope='EXPLORATORY_INNER_NOT_CHEMICAL_PROOF'))
    return dict(records=result,pairs=paired,scope='DEVELOPMENT_INNER_NOT_INDEPENDENT_TEST')

def generate(rid,root):
    run=within(root/'runs'/rid,root/'runs');v=view(run,root);info=v['inspection'];data,meta=load_dataset(info['dataset_id'],root)
    out=run/'auto';binding=dict(run_id=rid,dataset_id=info['dataset_id'],packet_sha256=meta['packet_sha256'],inspection_sha256=sha(run/'INSPECTION.json'))
    if out.exists():
        old=read(out/'AUTO_REPORT.json')
        if old['binding']!=binding or any(sha(out/k)!=h for k,h in old['artifact_sha256'].items()):raise ValueError('AUTO_ANALYSIS_IDENTITY_DRIFT')
        return old
    tmp=run/('auto_tmp_'+uuid.uuid4().hex);tmp.mkdir();axis=data['axis'];X=data['X'];max_lines=min(len(X),100)
    try:
        # The full packet stays intact; large displays use the first 100 in source order.
        f,ax=plt.subplots(figsize=(6,4));
        for row in X[:max_lines]:ax.plot(axis,row,lw=.8,alpha=.65,color='#167f91')
        unit=info['axis_summary']['unit'];ax.set(xlabel='Wavelength (nm)' if unit=='nm' else 'Channel coordinate (unit unverified)',ylabel='Signal (source native)',title='Uploaded spectra | '+str(len(X))+' samples');_save(f,tmp/'spectrum')
        with (tmp/'spectrum.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['sample_id']+axis.tolist())
            for sid,row in zip(data['sample_ids'].tolist(),X.tolist()):w.writerow([sid]+row)
        # Registry is reviewed independently; current schema has no independently verified instrument matching.
        from .nir_catalog import discover
        catalog=discover(info['material_declared'],unit);models=catalog.get('validated_models',[])
        predictions=[];rejections=[];instrument=info['source_declaration'].get('instrument_declared','UNKNOWN')
        applicability={'status':'NOT_APPLICABLE_MATERIAL_OR_AXIS_UNVERIFIED'}
        identity_status={'instrument':'UNVERIFIED','representation':'UNVERIFIED','model_deployment':'PER_TARGET_REVIEW_REQUIRED','wavelength_axis':'UPLOAD_AXIS_UNVERIFIED'}
        if info['material_declared']=='CORN' and unit=='nm' and np.array_equal(axis,np.arange(1100.,2500.,2.)):
            from .corn_applicability import screen,input_identity
            try:applicability=screen(X)
            except ValueError as e:applicability={'status':str(e)}
            try:
                input_identity(info['dataset_id'],meta);identity_status.update(instrument='REVIEWED_M5',representation='REVIEWED',wavelength_axis='M5_NM_ORDER_REVIEWED')
            except (ValueError,KeyError,OSError):pass
        if not info['diagnostic']['target_available']:
            from .nir_catalog import approved_model
            from .predict import predict
            for candidate in models:
                try:
                    if info['material_declared']=='CORN':raise ValueError('CORN_REQUIRES_REVIEWED_TARGET_ADAPTER')
                    model=approved_model(candidate['run_id'],info['material_declared'],root)
                    modelrun=within(root/'runs'/model['run_id'],root/'runs');proof=read(within(modelrun/model['validation_path'],modelrun))
                    # A user declaration must match an independently reviewed instrument list in the hashed proof.
                    allowed=proof.get('approved_instruments')
                    if instrument=='UNKNOWN' or not isinstance(allowed,list) or instrument not in allowed:raise ValueError('INSTRUMENT_COMPATIBILITY_NOT_VERIFIED')
                    pred=predict(model['run_id'],info['dataset_id'],root,result_parent=run)
                    predictions.append(dict(target=model['target'],unit=model['unit'],status='QUANTITATIVELY_PREDICTED',prediction=pred,validation_scope=proof['scope'],instrument_declaration=instrument))
                except (ValueError,KeyError,OSError) as e:rejections.append(dict(model_run_id=candidate['run_id'],target=candidate['target'],reason=str(e)))
        coefficient_figure=None;band_evidence=[]
        if info['material_declared']=='CORN' and not info['diagnostic']['target_available']:
            from .reviewed_handoff import predict_reviewed
            try:
                pred,model=predict_reviewed(info['dataset_id'],root,with_model=True)
                coefficient_figure=plsr_coefficient_figure(model,data['axis'],tmp,unit)
                band_evidence.extend(band_contributions(model,data['axis'],'protein'))
                predictions.append(dict(target='protein',unit=pred['unit'],status='QUANTITATIVELY_PREDICTED',prediction=pred,validation_scope=pred['validation_scope']))
            except (ValueError,KeyError,OSError) as e:
                if str(e)!='NO_REVIEWED_MODEL':rejections.append(dict(target='protein',reason=str(e)))
        extra_coefficients=[]
        if info['material_declared']=='CORN' and not info['diagnostic']['target_available']:
            from .reviewed_corn import predict as predict_corn
            for target in ('moisture','oil','starch'):
                try:
                    pred,model=predict_corn(target,info['dataset_id'],root,with_model=True)
                    stem=target+'_coefficients';plsr_coefficient_figure(model,data['axis'],tmp,unit,stem,target);extra_coefficients.append(dict(target=target,stem=stem))
                    band_evidence.extend(band_contributions(model,data['axis'],target))
                    predictions.append(dict(target=target,unit=pred['unit'],status='QUANTITATIVELY_PREDICTED',prediction=pred,validation_scope=pred['validation_scope']))
                except (ValueError,KeyError,OSError) as e:rejections.append(dict(target=target,reason=str(e)))
            if not any(x['target']=='protein' for x in predictions) and not any(x.get('target')=='protein' for x in rejections):rejections.append(dict(target='protein',reason='NO_COMPATIBLE_VALIDATED_MODEL'))
        if len({x['target'] for x in predictions})!=len(predictions):raise ValueError('AMBIGUOUS_MULTIPLE_MODELS_PER_TARGET')
        properties=[dict(name=p,status='POSSIBLE_PROPERTY',prediction='QUANTITATIVELY_PREDICTED' if any(x['target']==p for x in predictions) else 'INSUFFICIENT_EVIDENCE') for p in info['candidate_properties']]
        report=dict(schema='NIR_AUTO_REPORT_V2',binding=binding,scope='UPLOADED_INSPECTION_ONLY_NO_FIT',material=info['material_declared'],material_status=info['material_status'],source=info['source_declaration'],axis=info['axis_summary'],diagnostic=info['diagnostic'],properties=properties,literature_candidates=[dict(b,evidence_class='LITERATURE_SUPPORTED_BAND',experiment_status='NOT_TESTED') for b in info['literature_candidates']],literature_sources=info['literature_sources'],prediction_status='QUANTITATIVELY_PREDICTED' if predictions else 'NO_COMPATIBLE_VALIDATED_MODEL',predictions=predictions,model_rejections=rejections,figures=[dict(id='spectrum',files=['spectrum.png','spectrum.svg','spectrum.pdf'],source='spectrum.csv',source_scope='uploaded packet',method='raw spectra; no preprocessing',shown_samples=max_lines,total_samples=len(X),axis='declared coordinate, not independently verified',status='OBSERVED_SIGNAL_NOT_CHEMICAL_PROOF')],not_generated=['PREPROCESSED_SPECTRUM_NOT_EXECUTED','VALIDATION_SCATTER_NO_LINKED_RECEIPTS','RESIDUAL_NO_LINKED_RECEIPTS','IMPORTANCE_NO_FITTED_MODEL','BAND_ABLATION_NOT_TESTED','PCA_NOT_REQUESTED'],stop_reason='INSPECTION_AND_REVIEWED_INFERENCE_NO_TRAINING' if predictions else 'INSPECT_ONLY_NO_SUPERVISED_MODEL',new_fits=0,new_llm_calls=0,limitations=info['limitations']+['Displayed literature bands are not mapped to this upload without a verified axis binding.','Model registry alone does not establish instrument compatibility.'])
        report['applicability']=applicability
        report['input_identity_status']=identity_status
        report['band_contributions']=band_evidence
        if band_evidence:
            f,ax=plt.subplots(figsize=(6,4))
            for row in X[:max_lines]:ax.plot(axis,row,lw=.8,alpha=.65,color='#167f91')
            for b in band_evidence:ax.axvspan(*b['interval_nm'],color='#d77e30',alpha=.10)
            ax.set(xlabel='Wavelength (nm)',ylabel='Signal (source native)',title='Reviewed M5 input | literature candidate regions');_save(f,tmp/'spectrum_bands')
            report['figures'].append(dict(id='spectrum_bands',files=['spectrum_bands.'+e for e in ('png','svg','pdf')],source='spectrum.csv',status='LITERATURE_CANDIDATE_NOT_CHEMICAL_PROOF'))
        if predictions:
            report['limitations']=[x for x in report['limitations'] if not x.startswith('No new model fitting, quantitative concentration')]
            report['limitations'].append('No new fitting; a label-free query has no per-sample validation RMSE or R2.')
        if extra_coefficients and not coefficient_figure:report['not_generated'].remove('IMPORTANCE_NO_FITTED_MODEL')
        for f in extra_coefficients:report['figures'].append(dict(id=f['stem'],target=f['target'],files=[f['stem']+'.png',f['stem']+'.svg',f['stem']+'.pdf',f['stem']+'.csv'],source=f['stem']+'.csv',method='PLSR_COEFFICIENT_Y_RESCALED_X_PREPROCESSING_OUTPUT',status='MODEL_ASSOCIATION_NOT_CHEMICAL_IDENTITY'))
        for f in extra_coefficients:report['figures'].append(dict(id=f['stem']+'_vip',target=f['target'],files=[f['stem']+'_vip.'+e for e in ('png','svg','pdf','csv')],source=f['stem']+'_vip.csv',method='PLSR_VIP_SS_Y',status='MODEL_ASSOCIATION_NOT_CHEMICAL_IDENTITY'))
        if coefficient_figure:
            report['not_generated'].remove('IMPORTANCE_NO_FITTED_MODEL')
            report['figures'].append(dict(id='plsr_coefficients',target='protein',files=['plsr_coefficients.png','plsr_coefficients.svg','plsr_coefficients.pdf','plsr_coefficients.csv'],source='plsr_coefficients.csv',method=coefficient_figure['method'],status='MODEL_ASSOCIATION_NOT_CHEMICAL_IDENTITY'))
            report['figures'].append(dict(id='plsr_coefficients_vip',target='protein',files=['plsr_coefficients_vip.'+e for e in ('png','svg','pdf','csv')],source='plsr_coefficients_vip.csv',method='PLSR_VIP_SS_Y',status='MODEL_ASSOCIATION_NOT_CHEMICAL_IDENTITY'))
        if coefficient_figure:
            import shutil
            old=ROOT/'validation/protein_development_outer_figures';index=read(old/'SOURCE_INDEX.json')
            if index.get('model_sha256')!=next(x['prediction']['model_sha256'] for x in predictions if x['target']=='protein') or index.get('evaluation')!='HISTORICAL_DEVELOPMENT_NOT_NEW_INPUT_NOT_FINAL':raise ValueError('HISTORICAL_VALIDATION_BINDING')
            manifest=read(ROOT/'SOURCE_MANIFEST.json')['files']
            for name in index['figures']:
                for ext in ('png','svg','pdf'):
                    f=old/(name+'.'+ext);rel=f.relative_to(ROOT).as_posix()
                    if rel not in manifest or sha(f)!=manifest[rel]['sha256']:raise ValueError('HISTORICAL_FIGURE_DRIFT')
                    shutil.copyfile(f,tmp/f.name)
                report['figures'].append(dict(id=name,files=[name+'.png',name+'.svg',name+'.pdf'],status='HISTORICAL_DEVELOPMENT_OUTER_NOT_NEW_SAMPLE_NOT_FINAL',source=index['source_member']))
            report['historical_model_validation']=dict(model_sha256=index['model_sha256'],metrics=index['metrics'],scope=index['evaluation'])
            report['not_generated']=[v for v in report['not_generated'] if v not in ('VALIDATION_SCATTER_NO_LINKED_RECEIPTS','RESIDUAL_NO_LINKED_RECEIPTS')]
        if extra_coefficients:
            import shutil
            idx=read(ROOT/'validation/three_target_inner_figures/SOURCE_INDEX.json');manifest=read(ROOT/'SOURCE_MANIFEST.json')['files']
            for f in extra_coefficients:
                target=f['target'];entry=idx['figures'][target];chosen=next(x for x in predictions if x['target']==target)
                if entry['candidate_id']!=chosen['prediction']['candidate_id'] or entry['scope']!='INNER_CANDIDATE_BEFORE_FINAL_REFIT_NOT_INDEPENDENT':raise ValueError('PILOT_FIGURE_IDENTITY')
                for name in entry['figures']:
                    files=[]
                    for ext in ('png','svg','pdf'):
                        source=ROOT/'validation/three_target_inner_figures'/(name+'.'+ext);rel=source.relative_to(ROOT).as_posix()
                        if rel not in manifest or sha(source)!=manifest[rel]['sha256']:raise ValueError('PILOT_FIGURE_DRIFT')
                        shutil.copyfile(source,tmp/source.name);files.append(source.name)
                    report['figures'].append(dict(id=name,target=target,files=files,status='INNER_CANDIDATE_BEFORE_FINAL_REFIT_NOT_INDEPENDENT',source=entry['source_member'],metrics=entry['metrics']))
        if info['material_declared']=='CORN':
            from .corn_band_evidence import load as load_band_study
            study=load_band_study(root)
            report['band_experiments']='NOT_RUN'
            if study:
                import shutil
                report['band_experiments']=study['targets']
                for target,result in study['targets'].items():
                    for b in band_evidence:
                        if b['target']==target and b['interval_nm']==result['band_nm']:b.update(ablation=result,fold_stability='AVAILABLE_IN_TRAIN_FOLD_VIP')
                    for stem in ('ablation_delta','vip_stability'):
                        files=[]
                        for ext in ('png','svg','pdf','csv'):
                            source=root/'corn_band_studies/frozen_v3'/target/(stem+'.'+ext);name=target+'_'+stem+'.'+ext;rel=target+'/'+stem+'.'+ext
                            if study['artifact_sha256'].get(rel)!=sha(source):raise ValueError('BAND_STUDY_FIGURE_DRIFT')
                            shutil.copyfile(source,tmp/name);files.append(name)
                        report['figures'].append(dict(id=target+'_'+stem,target=target,files=files,scope='DEVELOPMENT_INNER_NOT_INDEPENDENT',status='OBSERVED_NOT_CHEMICAL_PROOF'))
        lines=['# NIR analysis report','','Dataset: '+info['dataset_id'],'Material: '+info['material_declared']+' (user declared)','Mode: inspection only, no model fit.','Candidate properties: '+', '.join(info['candidate_properties']),'Quantitative prediction: '+report['prediction_status'], 'Predictions: '+json.dumps(predictions,ensure_ascii=False),'Applicability: '+json.dumps(applicability,ensure_ascii=False),'Band model associations: '+json.dumps(band_evidence,ensure_ascii=False),'Paired band experiments: '+json.dumps(report.get('band_experiments','NOT_RUN'),ensure_ascii=False),'Raw spectrum: spectrum.svg / spectrum.pdf / spectrum.png (source: spectrum.csv).','Literature bands are hypotheses only.','Stop: '+report['stop_reason'],'Model validation, if available, is distinct from the current unlabelled sample; no chemical identification is claimed.','Instrument declaration: '+str(info['source_declaration'].get('instrument_declared','UNKNOWN')),'Band status: LITERATURE_SUPPORTED_BAND / NOT_TESTED; no precise assignment without axis proof.','Limitations: '+ '; '.join(report['limitations']),'Literature: '+ '; '.join(x['title']+' '+x['url'] for x in info['literature_sources']),'Candidates: '+json.dumps(info['literature_candidates'],ensure_ascii=False),'Figures and evidence: '+json.dumps(report['figures'],ensure_ascii=False),'Unavailable targets and reasons: '+json.dumps(rejections,ensure_ascii=False)]
        (tmp/'AUTO_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');report['artifact_sha256']={p.name:sha(p) for p in tmp.iterdir() if p.is_file()};write(tmp/'AUTO_REPORT.json',report);os.rename(tmp,out);return report
    except BaseException:
        # Preserve partial output for diagnosis without representing it as successful.
        raise


def generate_corn(run_id,archive,root):
    from .corn_science import receipts,pairs
    from .corn_replay import RUN,detail
    if archive:
        detail();run=RUN
        if read(run/'RUN.json')['run_id']!=run_id:raise ValueError('ARCHIVE_RUN_ID_MISMATCH')
    else:
        run=within(root/'runs'/run_id,root/'runs')
        if read(run/'RUN.json').get('kind')!='CORN_SCIENCE_V1':raise ValueError('CORN_RUN_REQUIRED')
        from .store import pilot_state
        if pilot_state(run,read(run/'RUN.json'),read(run/'STATUS.json'))['state'] not in ('COMPLETE','BLOCKED','PILOT_INNER_COMPLETE'):raise ValueError('RUN_MUST_BE_AT_REVIEWABLE_BOUNDARY')
    rs=receipts(run);ps=pairs(run)
    fingerprint=digest(dict(run=run_id,receipts=[r['receipt_sha256'] for r in rs],pairs=[p['pair_sha256'] for p in ps]))
    folder=root/'derived'/('corn_'+fingerprint);index=folder/'SOURCE_INDEX.json'
    if folder.exists():
        data=read(index)
        if data['source_digest']!=fingerprint or any(sha(folder/n)!=h for n,h in data['artifact_sha256'].items()):raise ValueError('CORN_FIGURE_IDENTITY_DRIFT')
        return data
    tmp=root/'derived'/('tmp_'+uuid.uuid4().hex);tmp.mkdir(parents=True)
    result=receipt_figures(run,tmp);result.update(figure_set=folder.name,run_id=run_id,source_digest=fingerprint,archive=archive)
    result['artifact_sha256']={p.name:sha(p) for p in tmp.iterdir() if p.is_file()};write(tmp/'SOURCE_INDEX.json',result)
    os.rename(tmp,folder);return result
