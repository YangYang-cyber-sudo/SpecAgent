"""Only server-produced, sealed models; label-free upload inference, no fitting."""
import argparse,json,uuid
import numpy as np
from .common import ROOT,STORE,read,write,key,sha,within,verify_engine,boot_engine
from .intake import load_dataset
def validate_query_axes(a,m,old,oldmeta):
 axis_unit=m['diagnostic']['axis_unit'];trained_unit=oldmeta['diagnostic']['axis_unit']
 unknown=('','UNKNOWN','UNSPECIFIED','SOURCE_NATIVE_AXIS_UNIT')
 if axis_unit.strip().upper() in unknown or trained_unit.strip().upper() in unknown or axis_unit!=trained_unit:raise ValueError('PREDICTION_AXIS_UNIT_UNKNOWN_OR_MISMATCH')
 if not np.array_equal(a['axis'],old['axis']) or a['channel_ids'].tolist()!=old['channel_ids'].tolist():raise ValueError('PREDICTION_AXIS_CHANNEL_MISMATCH')
def predict(run_id,dataset_id,root=STORE,result_parent=None):
 verify_engine();boot_engine()
 from study_runtime.common import digest as ndigest
 from specagent_v4.numerical import SpectralRegressor
 from study_runtime.baselines import RegisteredBaselineRegressor
 from study_runtime.v24_models import V24Regressor
 run=within(root/'runs'/key(run_id),root/'runs')
 if read(run/'STATUS.json')['state']!='COMPLETE':raise ValueError('SEALED_MODEL_RUN_REQUIRED')
 cfg=read(run/'CONFIG.json');binding=read(run/'native/MODEL_BINDING.json')
 modelpath=within(binding['path'],run/'native')
 if modelpath.name!='selected_model.joblib' or sha(modelpath)!=binding['sha256']:raise ValueError('TRUSTED_MODEL_HASH')
 a,m=load_dataset(dataset_id,root)
 if m['diagnostic']['target_available']:raise ValueError('PREDICT_INPUT_MUST_BE_LABEL_FREE')
 old,oldmeta=load_dataset(cfg['train_binding']['upload_id'],root)
 validate_query_axes(a,m,old,oldmeta)
 if set(a['sample_ids'].tolist())&set(old['sample_ids'].tolist()) or set(a['group_ids'].tolist())&set(old['group_ids'].tolist()):raise ValueError('QUERY_TRAIN_ID_GROUP_OVERLAP')
 if {ndigest(r.tolist()) for r in a['X']}&{ndigest(r.tolist()) for r in old['X']}:raise ValueError('QUERY_TRAIN_EXACT_DUPLICATE')
 import joblib
 model=joblib.load(modelpath) # No user model files or paths are accepted.
 if type(model) not in (SpectralRegressor,RegisteredBaselineRegressor,V24Regressor) or model.candidate['candidate_id']!=binding['candidate_id'] or ndigest(model.training_ids)!=binding['training_ids_sha']:raise ValueError('MODEL_IDENTITY')
 values=model.predict(a['X'])
 if len(values)!=len(a['X']) or not np.isfinite(values).all():raise ValueError('PREDICTION_VALUES')
 if result_parent is not None:
  result_parent=within(result_parent,root/'runs')
  owner=read(result_parent/'RUN.json')
  if owner.get('kind')!='NIR_INSPECTION_V1' or owner.get('dataset_id')!=dataset_id:raise ValueError('PREDICTION_OWNER_BINDING')
 p=(result_parent or run)/'inference'/('query_'+uuid.uuid4().hex);p.mkdir(parents=True)
 result=dict(mode='REAL_SAVED_MODEL_INFERENCE',new_training=False,new_fits=0,new_llm_calls=0,metrics='NOT_AVAILABLE_NO_QUERY_LABELS',
  model_run_id=run_id,candidate_id=binding['candidate_id'],model_sha256=binding['sha256'],dataset_id=dataset_id,
  query_sha256=m['packet_sha256'],predictions=[dict(sample_id=s,y_pred=float(v)) for s,v in zip(a['sample_ids'].tolist(),values)])
 write(p/'PREDICTIONS.json',result);return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--dataset-id',required=True);a=p.parse_args();print(json.dumps(predict(a.run_id,a.dataset_id),ensure_ascii=False))
