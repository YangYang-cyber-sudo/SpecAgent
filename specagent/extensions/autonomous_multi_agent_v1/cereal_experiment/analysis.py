"""Reports and figures exclusively from saved outer-fold predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,f1_score,precision_score,recall_score,roc_auc_score,average_precision_score,mean_squared_error,mean_absolute_error,r2_score,confusion_matrix,roc_curve,precision_recall_curve)
from sklearn.preprocessing import label_binarize

def scores(df,task):
    y=df.y_true.to_numpy(); p=df.y_pred.to_numpy()
    if task!='classification': return {'RMSE':float(np.sqrt(mean_squared_error(y,p))),'MAE':float(mean_absolute_error(y,p)),'R2':float(r2_score(y,p)),'Bias':float(np.mean(p-y))}
    classes=['barley','maize','wheat'];class_scores=df[['score_'+c for c in classes]].to_numpy(); binary=label_binarize(y,classes=classes)
    return {'Accuracy':float(accuracy_score(y,p)),'Balanced_accuracy':float(balanced_accuracy_score(y,p)),'Macro_F1':float(f1_score(y,p,average='macro')),'Precision_macro':float(precision_score(y,p,average='macro')),'Recall_macro':float(recall_score(y,p,average='macro')),'ROC_AUC_OVR_macro':float(roc_auc_score(binary,class_scores,average='macro')),'Macro_AP':float(average_precision_score(binary,class_scores,average='macro'))}

def save(root,name,df):
    plt.tight_layout();plt.savefig(root/(name+'.png'),dpi=300);plt.savefig(root/(name+'.svg'));plt.close();df.to_csv(root/(name+'.csv'),index=False)

def spectra_plots(root,X,axis):
    from .experiment import SpectralTransform
    folder=Path(root)/'spectra';folder.mkdir()
    rows=[]
    for mode in ['RAW','SNV','SG1']:
        value=SpectralTransform(mode).transform(X); mean=value.mean(axis=0); sd=value.std(axis=0)
        plt.figure();plt.plot(np.asarray(axis,dtype=int),mean);plt.fill_between(np.asarray(axis,dtype=int),mean-sd,mean+sd,alpha=.2);plt.xlabel('Wavelength (nm)');plt.ylabel('Stored / transformed signal');plt.title(mode+' mean ± SD (descriptive)')
        dat=pd.DataFrame({'wavelength_nm':np.asarray(axis,dtype=int),'mean':mean,'sd':sd});save(folder,'spectra_'+mode,dat)

def analyze(root,task,smoke=False):
    root=Path(root);df=pd.read_csv(root/'predictions.csv');metrics=[]
    for (model,rep),part in df.groupby(['model','repeat']):
        summary=scores(part,task)
        if task=='classification':
            per_fold=[scores(v,task) for _,v in part.groupby('fold')]
            for name in ('ROC_AUC_OVR_macro','Macro_AP'):summary[name]=float(np.mean([x[name] for x in per_fold]))
        metrics.append({'model':model,'repeat':int(rep),**summary})
    frame=pd.DataFrame(metrics);frame.to_csv(root/'metrics_by_repeat.csv',index=False)
    folds=[]
    for (model,rep,fold),part in df.groupby(['model','repeat','fold']):
        # ROC and PR can be undefined for a fold lacking a class; folds are stratified.
        folds.append({'model':model,'repeat':int(rep),'fold':int(fold),**scores(part,task)})
    pd.DataFrame(folds).to_csv(root/'metrics_by_fold.csv',index=False)
    summary=frame.groupby('model').agg(['mean','std']);summary.to_csv(root/'metrics_summary.csv')
    plotroot=root/'figures';plotroot.mkdir(exist_ok=True)
    key='Balanced_accuracy' if task=='classification' else 'RMSE'
    plt.figure();frame.boxplot(column=key,by='model',rot=20);plt.suptitle('');plt.title('Repeated outer-fold OOF');plt.ylabel(key);save(plotroot,'model_comparison',frame)
    choices=json.loads((root/'choices.json').read_text(encoding='utf-8'))
    choice_df=pd.DataFrame([{'model':x['model'],'repeat':x['repeat'],'fold':x['fold'],'preprocessing':x['best_params']['spectral__method']} for x in choices])
    paired=pd.DataFrame(folds).merge(choice_df,on=['model','repeat','fold'],validate='one_to_one')
    by_pre=paired.groupby('preprocessing')[key].agg(['mean','std','count']).reset_index()
    plt.figure();plt.bar(by_pre.preprocessing,by_pre['mean']);plt.ylabel(key);plt.title('Selected preprocessing: descriptive, not controlled comparison');save(plotroot,'preprocessing_descriptive',by_pre)
    results=[{'model':c['model'],'repeat':c['repeat'],'fold':c['fold'],'preprocessing':r['params']['spectral__method'],'inner_score':r['mean_score']} for c in choices for r in c.get('inner_results',[])]
    if results:
        rr=pd.DataFrame(results).groupby(['model','repeat','fold','preprocessing'])['inner_score'].max().reset_index(); rr.to_csv(root/'preprocessing_inner_scores.csv',index=False)
        table=rr.groupby('preprocessing')['inner_score'].agg(['mean','std']).reset_index();plt.figure();plt.bar(table.preprocessing,table['mean']);plt.title('Best inner CV score by preprocessing (exploratory)');plt.ylabel('CV score, higher is better');save(plotroot,'preprocessing_inner',table)
    for model,part in df.groupby('model'):
        # Show a single complete repeat without treating five repeated predictions as independent samples.
        part=part[part.repeat==0].copy()
        if task=='classification':
            labels=['barley','maize','wheat'];cm=confusion_matrix(part.y_true,part.y_pred,labels=labels)
            for norm in [False,True]:
                vals=cm/cm.sum(axis=1,keepdims=True) if norm else cm
                plt.figure();plt.imshow(vals,cmap='Blues');plt.xticks(range(3),labels);plt.yticks(range(3),labels);plt.xlabel('Predicted');plt.ylabel('Reference');plt.colorbar();save(plotroot,model+('_confusion_normalized' if norm else '_confusion'),pd.DataFrame(vals,index=labels,columns=labels).rename_axis('reference').reset_index())
            for kind in ['ROC','PR']:
                curves=[];plt.figure();curve_part=part[part.fold==0]
                for label in labels:
                    truth=(curve_part.y_true==label).astype(int);class_score=curve_part['score_'+label]
                    if kind=='ROC': x,y,_=roc_curve(truth,class_score);xlabel,ylabel='False positive rate','True positive rate'
                    else: y,x,_=precision_recall_curve(truth,class_score);xlabel,ylabel='Recall','Precision'
                    plt.plot(x,y,label=label);curves.extend({'class':label,'x':float(a),'y':float(b)} for a,b in zip(x,y))
                plt.xlabel(xlabel);plt.ylabel(ylabel);plt.title('Development OOF: repeat 0, fold 0');plt.legend();save(plotroot,model+'_'+kind,pd.DataFrame(curves))
            wrong=part[part.y_true!=part.y_pred];wrong.to_csv(plotroot/(model+'_misclassified.csv'),index=False)
            err=part.assign(error=(part.y_true!=part.y_pred).astype(int)).groupby('y_true')['error'].agg(['sum','count']).reset_index()
            plt.figure();plt.bar(err.y_true,err['sum']);plt.ylabel('Misclassified samples');plt.xlabel('Reference class');save(plotroot,model+'_errors',err)
        else:
            part['residual']=part.y_pred-part.y_true
            plt.figure();plt.scatter(part.y_true,part.y_pred,s=14);lo=min(part.y_true.min(),part.y_pred.min());hi=max(part.y_true.max(),part.y_pred.max());plt.plot([lo,hi],[lo,hi],'k--');plt.xlabel('Reference, source-native');plt.ylabel('Predicted, source-native');save(plotroot,model+'_prediction',part)
            plt.figure();plt.scatter(part.y_pred,part.residual,s=14);plt.axhline(0,color='black');plt.xlabel('Predicted');plt.ylabel('Residual');save(plotroot,model+'_residual',part)
            plt.figure();plt.hist(part.residual,bins=15);plt.xlabel('Residual');save(plotroot,model+'_residual_distribution',part)
    if (root/'pls_importance_by_fold.csv').exists():
        imp=pd.read_csv(root/'pls_importance_by_fold.csv'); agg=imp.groupby('wavelength_nm')[['vip','coefficient_transformed_scaled']].agg(['mean','std']);agg.columns=['_'.join(x) for x in agg.columns];agg=agg.reset_index()
        for key in ['vip','coefficient_transformed_scaled']:
            plt.figure();plt.plot(agg.wavelength_nm,agg[key+'_mean']);plt.fill_between(agg.wavelength_nm.to_numpy(),(agg[key+'_mean']-agg[key+'_std'].fillna(0)).to_numpy(),(agg[key+'_mean']+agg[key+'_std'].fillna(0)).to_numpy(),alpha=.2);plt.xlabel('Wavelength (nm)');plt.ylabel(key);plt.title('Model association: transformed channels, not causality');save(plotroot,'PLSR_'+key,agg)
    if (root/'pls_importance_by_fold.csv').exists():
        imp=pd.read_csv(root/'pls_importance_by_fold.csv');imp['band_start_nm']=1100+100*((imp.wavelength_nm-1100)//100)
        bands=imp.groupby(['repeat','fold','band_start_nm'])['vip'].mean().reset_index()
        band_summary=bands.groupby('band_start_nm')['vip'].agg(['mean','std']).reset_index()
        plt.figure();plt.bar(band_summary.band_start_nm.astype(str),band_summary['mean']);plt.xticks(rotation=45);plt.xlabel('Fixed band start (nm), width 100 nm');plt.ylabel('Mean VIP');plt.title('Exploratory model association, not causality');save(plotroot,'PLSR_band_vip',band_summary)
    limitations=['OOF results are development evaluation, not independent external validation.','Unknown physical representation, physical batch and repeated-measure identity limit interpretation.','Learning curves use hyperparameters selected on the full outer-training partition and are descriptive, not independent selection estimates. Refit-ablation is not implemented. VIP/coefficient fold variation is exploratory; preprocessing can differ between folds and values describe transformed channels.']
    summary_json={'task':task,'scope':'SMOKE_NOT_FINAL' if smoke else 'REPEATED_DEVELOPMENT_OOF','repeat_metrics':metrics,'limitations':limitations}
    (root/'CORDOBA_EXPERIMENT_SUMMARY.json').write_text(json.dumps(summary_json,indent=2),encoding='utf-8')
    title={'classification':'CLASSIFICATION','Moisture':'MOISTURE','Protein':'PROTEIN'}[task]
    audit=json.loads((root/'DATA_AUDIT.json').read_text(encoding='utf-8')); plan=json.loads((root/'PLAN.json').read_text(encoding='utf-8'))
    text=('# Córdoba '+title+' report\n\nStatus: '+plan['run_status']+'; split: '+plan['split_mode']+'.\n\n'
      '## Data quality and leakage checks\n'+'Samples: '+str(audit['samples'])+'; suspicious near pairs: '+str(len(audit['near_duplicate_pairs']))+'. Details: DATA_AUDIT.json and DATA_AUDIT_PAIRS.csv. Groups: GROUPS.csv. Fold and inner member assignments: FOLDS.json. Fitted transforms and model selection run inside training folds. In random sensitivity mode related samples may cross folds; it is not the primary result. Batch and physical identity unknown.\n\n'
      '## Methods and hyperparameters\nFrozen configuration: PLAN.json; selected parameters per fold: choices.json. SVM ROC/PR use uncalibrated decision_function scores; other classifiers use predict_proba. Macro_AP is macro-averaged average precision, not trapezoidal PR area.\n\n'
      '## Results\n'+summary.to_string()+'\n\nPer-fold: metrics_by_fold.csv; per-repeat: metrics_by_repeat.csv. Predictions and error samples: predictions.csv and figures/.\n\n'
      '## Spectra and model association\nSpectra: spectra/. VIP and coefficients (where supported): figures/ and pls_importance_by_fold.csv. Statistical association is not chemical causation.\n\n'
      '## Limitations\n'+''.join('- '+x+'\n' for x in limitations))
    (root/('CORDOBA_'+title+'_REPORT.md')).write_text(text,encoding='utf-8')
