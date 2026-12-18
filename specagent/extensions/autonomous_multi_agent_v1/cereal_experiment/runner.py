"""Same-domain Córdoba nested CV then separately authorized final candidate fit."""
import argparse, hashlib, json, platform, shutil
from pathlib import Path
import joblib, numpy as np, scipy, sklearn
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from . import experiment
from .data_gate import load_data, audit, assert_clean, groups_from_pairs, AXIS

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def final_fit(dataset,evaluation,out,authorized=False):
 if not authorized:raise ValueError('FINAL_FIT_REQUIRES_EXPLICIT_AUTHORIZATION')
 evaluation=Path(evaluation);out=Path(out)
 if out.exists():raise ValueError('OUTPUT_ALREADY_EXISTS')
 receipt=json.loads((evaluation/'experiment_receipt.json').read_text(encoding='utf8'))
 if receipt.get('task')!='classification' or receipt.get('scope')!='REPEATED_DEVELOPMENT_OOF_NOT_EXTERNAL' or receipt.get('dataset_sha256')!=digest(dataset):raise ValueError('FULL_MATCHED_EVALUATION_REQUIRED')
 folds=json.loads((evaluation/'FOLDS.json').read_text(encoding='utf8'))
 if len(folds)!=25:raise ValueError('FULL_25_FOLDS_REQUIRED')
 if not (evaluation/'classifier_selected_oof.csv').is_file() or not (evaluation/'classifier_selected_metrics.json').is_file():raise ValueError('SELECTED_OOF_EVALUATION_REQUIRED')
 data,hashes=load_data(dataset);quality=audit(data);assert_clean(quality);groups=groups_from_pairs(data,quality['near_duplicate_pairs'])
 X=data[AXIS].to_numpy(float);y=data.Cereal.astype(str).str.lower().to_numpy();ids=(data.source_dataset.astype(str)+':'+data.source_file_class.astype(str)+':'+data.ID.astype(str)).tolist()
 if len(ids)!=468 or len(set(ids))!=468 or not np.isfinite(X).all():raise ValueError('DATA_IDENTITY_INVALID')
 predictions=pd.read_csv(evaluation/'predictions.csv',dtype={'sample_id':str})
 if set(predictions.model)!=set(experiment.candidates('classification')) or len(predictions)!=25*3*len(X)//5:raise ValueError('INCOMPLETE_OOF_PREDICTIONS')
 selected_oof=pd.read_csv(evaluation/'classifier_selected_oof.csv',dtype={'sample_id':str});choices=json.loads((evaluation/'choices.json').read_text(encoding='utf8'))
 if len(selected_oof)!=5*len(X):raise ValueError('INCOMPLETE_SELECTED_OOF')
 for f in folds:
  train=np.asarray(f['train'],int);test=np.asarray(f['test'],int)
  if set(train)&set(test) or set(train)|set(test)!=set(range(len(X))) or set(groups[train])&set(groups[test]) or len(f['inner'])!=3:raise ValueError('INVALID_OUTER_MEMBERSHIP')
  for inner_fold in f['inner']:
   it=set(inner_fold['train']);iv=set(inner_fold['validation'])
   if it&iv or it|iv!=set(train) or set(groups[list(it)])&set(groups[list(iv)]):raise ValueError('INVALID_INNER_MEMBERSHIP')
  for model in experiment.candidates('classification'):
   rows=predictions[(predictions.model==model)&(predictions.repeat==f['repeat'])&(predictions.fold==f['fold'])]
   if set(rows.row_index)!=set(test) or len(rows)!=len(test) or any(str(row.sample_id)!=str(data.ID.iloc[int(row.row_index)]) or str(row.y_true)!=y[int(row.row_index)] for row in rows.itertuples()):raise ValueError('OOF_IDENTITY_MISMATCH')
  options=[x for x in choices if x['repeat']==f['repeat'] and x['fold']==f['fold']]
  if len(options)!=3 or any(not np.isfinite(x['inner_score']) for x in options):raise ValueError('INNER_SELECTION_INCOMPLETE')
  selected=sorted(options,key=lambda x:(-x['inner_score'],x['model']))[0]['model']
  expected=predictions[(predictions.model==selected)&(predictions.repeat==f['repeat'])&(predictions.fold==f['fold'])].sort_values('row_index').reset_index(drop=True)
  actual=selected_oof[(selected_oof.repeat==f['repeat'])&(selected_oof.fold==f['fold'])].sort_values('row_index').reset_index(drop=True)
  if len(expected)!=len(actual):raise ValueError('SELECTED_OOF_BINDING_MISMATCH')
  for column in expected.columns:
   if pd.api.types.is_numeric_dtype(expected[column]):ok=np.allclose(expected[column],actual[column],rtol=0,atol=1e-12,equal_nan=True)
   else:ok=expected[column].equals(actual[column])
   if not ok:raise ValueError('SELECTED_OOF_BINDING_MISMATCH:'+column)
 inner=experiment.group_splits(y,groups,3,923,True)
 pipe=Pipeline([('spectral',experiment.SpectralTransform()),('scale',StandardScaler()),('model',experiment.candidates('classification')['LDA'][0])]);grid=[]
 for model,(estimator,params) in experiment.candidates('classification').items():grid.append({'spectral__method':['RAW','SNV','SG1'],'model':[estimator],**params})
 # Selection is exclusively group CV on the full development data, never outer scores.
 search=GridSearchCV(pipe,grid,scoring='balanced_accuracy',cv=inner,refit=True,error_score='raise',n_jobs=1);search.fit(X,y)
 out.mkdir(parents=True);model=out/'cereal_classifier.joblib';joblib.dump(search.best_estimator_,model,compress=3)
 reference=out/'training_spectra.npy';np.save(reference,X,allow_pickle=False)
 shutil.copyfile(evaluation/'classifier_selected_oof.csv',out/'cereal_classifier_oof_predictions.csv')
 metrics=json.loads((evaluation/'classifier_selected_metrics.json').read_text(encoding='utf8'))
 (out/'cereal_classifier_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf8')
 choices={k:(type(v).__name__ if k=='model' else v) for k,v in search.best_params_.items()}
 meta={'schema':'CORDOBA_CEREAL_CLASSIFIER_V1','deployment_status':'REVIEW_REQUIRED_NOT_APPROVED','independent_validation':False,'validation_scope':'GROUP_AWARE_REPEATED_DEVELOPMENT_OOF_NOT_CROSS_SOURCE','dataset_sha256':digest(dataset),'csv_sha256':hashes,'doi':'10.5281/zenodo.16759587','instrument':'FOSS_NIRSystem5000','spectral_axis':{'start_nm':1100,'end_nm':2498,'step_nm':2,'channels':700},'numerical_representation':'AS_STORED_EXPORT_UNVERIFIED','geometry':'REFLECTANCE','training_sample_ids':ids,'classes':search.best_estimator_.classes_.tolist(),'chosen_parameters':choices,'training_spectra_sha256':digest(reference),'model_sha256':digest(model),'evaluation_receipt_sha256':digest(evaluation/'experiment_receipt.json'),'folds_sha256':digest(evaluation/'FOLDS.json'),'prediction_file_sha256':digest(evaluation/'predictions.csv'),'metrics_file_sha256':digest(evaluation/'metrics_by_repeat.csv'),'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'final_selection':'GROUP_CV_BALANCED_ACCURACY','source_limit':'CLASS_FILE_AND_CEREAL_CONFOUNDED_SINGLE_SOURCE'}
 (out/'cereal_classifier_metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
 (out/'cereal_classifier_SHA256.json').write_text(json.dumps({p.name:digest(p) for p in (model,reference,out/'cereal_classifier_metadata.json',out/'cereal_classifier_oof_predictions.csv',out/'cereal_classifier_metrics.json')},indent=2)+'\n',encoding='utf8')
 return meta

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--mode',choices=['evaluate','finalize'],required=True);p.add_argument('--out',required=True);p.add_argument('--evaluation');p.add_argument('--authorize-final-fit',action='store_true');a=p.parse_args()
 if a.mode=='evaluate':
  experiment.run(a.dataset,'classification',a.out,split_mode='group',smoke=False)
  from .selected_oof import create
  create(a.out)
 else:
  if not a.evaluation:raise ValueError('EVALUATION_REQUIRED')
  final_fit(a.dataset,a.evaluation,a.out,a.authorize_final_fit)
if __name__=='__main__':main()
