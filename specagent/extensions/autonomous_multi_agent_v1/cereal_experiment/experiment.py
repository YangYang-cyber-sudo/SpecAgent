"""Frozen repeated nested CV; no test-fold driven model selection."""
import argparse, json, time, hashlib, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import scipy
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, RepeatedKFold, RepeatedStratifiedKFold, KFold, StratifiedKFold
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR, SVC
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from .data_gate import load_data, audit, assert_clean, groups_from_pairs, AXIS
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import GroupKFold

class SpectralTransform(BaseEstimator, TransformerMixin):
    def __init__(self, method='RAW'): self.method=method
    def fit(self,X,y=None): return self
    def transform(self,X):
        X=np.asarray(X,float)
        if self.method=='RAW': return X.copy()
        if self.method=='SG1': return savgol_filter(X,11,3,deriv=1,delta=2,axis=1)
        if self.method=='SNV':
            sd=X.std(axis=1,keepdims=True)
            if np.any(sd<=1e-12): raise ValueError('CONSTANT_SPECTRUM')
            return (X-X.mean(axis=1,keepdims=True))/sd
        raise ValueError('UNKNOWN_PREPROCESS')

def candidates(task):
    if task=='classification':
        return {'SVM_RBF':(SVC(probability=False,decision_function_shape="ovr",random_state=42),{'model__C':[0.1,1,10]}),
          'LOGISTIC':(LogisticRegression(max_iter=3000,random_state=42),{'model__C':[0.1,1,10]}),
          'LDA':(LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'),{})}
    return {'PLSR':(PLSRegression(),{'model__n_components':[2,5,10]}), 'SVR_RBF':(SVR(),{'model__C':[0.1,1,10]}),
            'RIDGE':(Ridge(),{'model__alpha':[0.1,1,10]}), 'EXTRA_TREES':(ExtraTreesRegressor(n_estimators=100,random_state=42,n_jobs=1),{'model__min_samples_leaf':[2,4]})}

def group_splits(y, groups, n_splits, seed, classification):
    groups=np.asarray(groups); y=np.asarray(y); rng=np.random.RandomState(seed)
    unique=np.unique(groups)
    if len(unique)<n_splits: raise ValueError('INSUFFICIENT_GROUPS')
    if classification:
        assignment={}
        for label in sorted(np.unique(y)):
            gs=np.unique(groups[y==label])
            if any(len(np.unique(y[groups==g])) != 1 for g in gs): raise ValueError('MIXED_CLASS_DUPLICATE_GROUP_REQUIRES_REVIEW')
            if len(gs)<n_splits: raise ValueError('INSUFFICIENT_GROUPS_PER_CLASS')
            rng.shuffle(gs); loads=[0]*n_splits
            for g in sorted(gs,key=lambda g:-int(np.sum(groups==g))):
                k=int(np.argmin(loads)); assignment[g]=k; loads[k]+=int(np.sum(groups==g))
        split=[(np.flatnonzero(np.array([assignment[g]!=k for g in groups])),np.flatnonzero(np.array([assignment[g]==k for g in groups]))) for k in range(n_splits)]
    else:
        shuffled=unique.copy();rng.shuffle(shuffled);mapped={g:i for i,g in enumerate(shuffled)}
        split=list(GroupKFold(n_splits=n_splits).split(np.zeros(len(y)),y,[mapped[g] for g in groups]))
    for tr,te in split:
        if set(groups[tr]) & set(groups[te]) or not len(tr) or not len(te): raise ValueError('GROUP_LEAKAGE')
    return split

def classification_scores(model_name, estimator, X):
    """Columns follow estimator.classes_; decision scores are not probabilities."""
    if model_name == 'SVM_RBF':
        scores=np.asarray(estimator.decision_function(X))
        kind='DECISION_FUNCTION_OVR'
    else:
        scores=np.asarray(estimator.predict_proba(X))
        kind='PREDICT_PROBA'
    classes=np.asarray(estimator.classes_)
    if scores.ndim!=2 or scores.shape!=(len(X),len(classes)) or not np.isfinite(scores).all():
        raise ValueError('INVALID_CLASSIFICATION_SCORES')
    return scores, classes, kind

def plan(task):
    return {'task':task,'axis_nm':AXIS,'outer':{'folds':5,'repeats':5,'seed':42},'inner':{'folds':3,'shuffle':True,'seed':123},'preprocess':['RAW','SNV','SG1'],'models':{name:{'parameters':params} for name,(_,params) in candidates(task).items()}, 'selection_metric':'balanced_accuracy' if task=='classification' else 'neg_root_mean_squared_error', 'scaling':'StandardScaler fitted inside each inner fold', 'warning':'Historical Córdoba samples have been used in earlier work; OOF is not an independent external test.'}

def run(dataset,task,out,split_mode='group',smoke=False):
    start=time.monotonic(); root=Path(out)
    if root.exists(): raise ValueError('OUTPUT_ALREADY_EXISTS')
    root.mkdir(parents=True)
    data, hashes=load_data(dataset); quality=audit(data)
    if task=='classification':
        sources={str(k):sorted(str(x) for x in g.Cereal.unique()) for k,g in data.groupby('source_dataset')}
        files={str(k):sorted(str(x) for x in g.Cereal.unique()) for k,g in data.groupby('source_file_class')}
        (root/'SOURCE_DOMAIN_AUDIT.json').write_text(json.dumps({'source_to_classes':sources,'class_file_to_classes':files,'source_dataset_count':len(sources),'class_files_are_not_independent_domains':True,'cross_source_validation':'NOT_ESTABLISHED_SINGLE_OFFICIAL_DATASET','warning':'Class file and label coincide by construction; file identifiers are excluded from features.'},indent=2),encoding='utf-8')
    (root/'DATA_AUDIT.json').write_text(json.dumps(quality,ensure_ascii=False,indent=2),encoding='utf-8')
    (root/'DATA_AUDIT_PAIRS.csv').write_text(pd.DataFrame(quality['near_duplicate_pairs']).to_csv(index=False),encoding='utf-8')
    assert_clean(quality)
    if task not in ['classification','Moisture','Protein']: raise ValueError('INVALID_TASK')
    data['duplicate_group']=groups_from_pairs(data,quality['near_duplicate_pairs'])
    data[['source_dataset','source_file_class','ID','duplicate_group']].to_csv(root/'GROUPS.csv',index=False)
    df=data if task=='classification' else data[data.Cereal.astype(str).str.lower()=='maize'].reset_index(drop=True)
    X=df.loc[:,AXIS].to_numpy(float)
    y=df.Cereal.astype(str).str.lower().to_numpy() if task=='classification' else pd.to_numeric(df[task],errors='raise').to_numpy(float)
    if task!='classification' and not np.isfinite(y).all(): raise ValueError('INVALID_TARGET')
    splitter=RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=42) if task=='classification' else RepeatedKFold(n_splits=5,n_repeats=5,random_state=42)
    groups=df.duplicate_group.to_numpy()
    splits=([pair for repeat in range(5) for pair in group_splits(y,groups,5,42+repeat,task=='classification')] if split_mode=='group' else list(splitter.split(X,y)))
    if smoke: splits=splits[:1]
    config=plan(task);config.update({'split_mode':split_mode,'run_status':'SMOKE_NOT_FINAL' if smoke else 'FULL_DEVELOPMENT','group_thresholds':quality['near_thresholds']})
    (root/'PLAN.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    manifests=[]
    for i,(tr,te) in enumerate(splits):
        inner=(group_splits(y[tr],groups[tr],3,123+i,task=='classification') if split_mode=='group' else list((StratifiedKFold(3,shuffle=True,random_state=123) if task=='classification' else KFold(3,shuffle=True,random_state=123)).split(X[tr],y[tr])))
        manifests.append({'repeat':i//5,'fold':i%5,'train':tr.tolist(),'test':te.tolist(),'inner':[{'train':tr[a].tolist(),'validation':tr[b].tolist()} for a,b in inner]})
    (root/'FOLDS.json').write_text(json.dumps(manifests,indent=2),encoding='utf-8')
    rows=[]; choices=[]; importance=[]
    for i,(tr,te) in enumerate(splits):
        if set(tr)&set(te) or len(set(tr)|set(te))!=len(X): raise ValueError('FOLD_LEAKAGE')
        inner=(group_splits(y[tr],groups[tr],3,123+i,task=='classification') if split_mode=='group' else (StratifiedKFold(3,shuffle=True,random_state=123) if task=='classification' else KFold(3,shuffle=True,random_state=123)))
        for name,(model,params) in candidates(task).items():
            pipe=Pipeline([('spectral',SpectralTransform()),('scale',StandardScaler()),('model',model)])
            search=GridSearchCV(pipe,{'spectral__method':['RAW','SNV','SG1'],**params},scoring=('balanced_accuracy' if task=='classification' else make_scorer(lambda a,b: np.sqrt(mean_squared_error(a,b)),greater_is_better=False)),cv=inner,refit=True,error_score='raise',n_jobs=1)
            search.fit(X[tr],y[tr]); pred=np.asarray(search.predict(X[te])).reshape(-1)
            if task!='classification' and not np.isfinite(pred).all(): raise ValueError('NONFINITE_PREDICTION')
            if name=='PLSR':
                fitted=search.best_estimator_.named_steps['model']; T=fitted.x_scores_; W=fitted.x_weights_; Q=fitted.y_loadings_; ss=np.sum(T*T,axis=0)*np.sum(Q*Q,axis=0)
                norm=np.sum(W*W,axis=0); total=np.sum(ss)
                if total>0 and np.all(norm>0):
                    vip=np.sqrt(len(AXIS)*((W*W/norm)@ss)/total); coef=np.asarray(fitted.coef_).reshape(-1)
                    for ch,(v,c) in enumerate(zip(vip,coef)):
                        importance.append({'repeat':i//5,'fold':i%5,'wavelength_nm':int(AXIS[ch]),'vip':float(v),'coefficient_transformed_scaled':float(c),'preprocessing':search.best_params_['spectral__method']})
            if task=='classification':
                class_scores,classes,score_kind=classification_scores(name,search,X[te])
            else:
                class_scores,classes,score_kind=None,[],None
            choices.append({'repeat':i//5,'fold':i%5,'model':name,'best_params':search.best_params_,'inner_score':float(search.best_score_), 'inner_candidates':len(search.cv_results_['params']),'inner_results':[{'params':params,'mean_score':float(value)} for params,value in zip(search.cv_results_['params'],search.cv_results_['mean_test_score'])]})
            for j,k in enumerate(te):
                row={'repeat':i//5,'fold':i%5,'model':name,'sample_id':str(df.ID.iloc[k]),'source_dataset':df.source_dataset.iloc[k],'source_file_class':df.source_file_class.iloc[k],'row_index':int(k),'y_true':y[k].item() if hasattr(y[k],'item') else y[k], 'y_pred':pred[j].item() if hasattr(pred[j],'item') else pred[j]}
                if class_scores is not None:
                    row['score_type']=score_kind
                    for c,v in zip(classes,class_scores[j]): row['score_'+str(c)]=float(v)
                rows.append(row)
    pd.DataFrame(rows).to_csv(root/'predictions.csv',index=False)
    if importance: pd.DataFrame(importance).to_csv(root/'pls_importance_by_fold.csv',index=False)
    from .analysis import spectra_plots
    spectra_plots(root,X,AXIS)
    (root/'choices.json').write_text(json.dumps(choices,indent=2),encoding='utf-8')
    receipt={'schema':'CORDOBA_EXPERIMENT_V1','task':task,'dataset_sha256':hashlib.sha256(Path(dataset).read_bytes()).hexdigest(),'csv_sha256':hashes,'runtime_seconds':time.monotonic()-start,'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'results':'predictions.csv','scope':'SMOKE_NOT_FINAL' if smoke else 'REPEATED_DEVELOPMENT_OOF_NOT_EXTERNAL','explicit_note':'Each model has identical outer splits; hyperparameters and preprocessing are selected only on inner training data.'}
    (root/'experiment_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    from .analysis import analyze
    analyze(root,task,smoke=smoke)
    from .learning_curve import make_learning
    receipt['additional_learning_curve_fits']=make_learning(dataset,root,task)
    (root/'experiment_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    return receipt

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--task',choices=['classification','Moisture','Protein'],required=True);p.add_argument('--out',required=True);p.add_argument('--mode',choices=['audit','execute'],default='audit');p.add_argument('--split-mode',choices=['group','random'],default='group');p.add_argument('--smoke',action='store_true');args=p.parse_args()
    if args.mode=='execute': run(args.dataset,args.task,args.out,args.split_mode,args.smoke)
    else:
        df,h=load_data(args.dataset); a=audit(df); root=Path(args.out)
        if root.exists(): raise ValueError('OUTPUT_ALREADY_EXISTS')
        root.mkdir(parents=True);(root/'DATA_AUDIT.json').write_text(json.dumps({'audit':a,'hashes':h},indent=2),encoding='utf-8')
        assert_clean(a)

if __name__=='__main__': main()

