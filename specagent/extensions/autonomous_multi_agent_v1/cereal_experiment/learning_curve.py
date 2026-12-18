"""Supplementary fixed-hyperparameter learning curves on outer train subsets."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score,mean_squared_error
from .experiment import SpectralTransform,candidates
from .data_gate import load_data,AXIS

def make_learning(dataset,root,task):
    root=Path(root); data,_=load_data(dataset)
    df=data if task=='classification' else data[data.Cereal.astype(str).str.lower()=='maize'].reset_index(drop=True)
    groups=pd.read_csv(root/'GROUPS.csv',dtype={'ID':str})
    df=df.merge(groups,on=['source_dataset','source_file_class','ID'],how='left',validate='one_to_one',sort=False)
    x=df[AXIS].to_numpy(float);y=df.Cereal.to_numpy() if task=='classification' else df[task].to_numpy(float)
    plan=json.loads((root/'PLAN.json').read_text(encoding='utf-8'));folds=json.loads((root/'FOLDS.json').read_text(encoding='utf-8'));choices=json.loads((root/'choices.json').read_text(encoding='utf-8'));rows=[]
    for f in folds:
        tr=np.array(f['train']);te=np.array(f['test']); r=f['repeat']; fold=f['fold'];rng=np.random.RandomState(1000+5*r+fold)
        for choice in [c for c in choices if c['repeat']==r and c['fold']==fold]:
            name=choice['model'];model=clone(candidates(task)[name][0]);pipe=Pipeline([('spectral',SpectralTransform()),('scale',StandardScaler()),('model',model)]);pipe.set_params(**choice['best_params'])
            for fraction in [.5,.75]:
                selected=[]
                if task=='classification':
                    for cls in np.unique(y[tr]):
                        groups=np.unique(df.duplicate_group.to_numpy()[tr][y[tr]==cls]);rng.shuffle(groups);selected.extend(groups[:max(1,int(np.ceil(len(groups)*fraction)))])
                else:
                    groups=np.unique(df.duplicate_group.to_numpy()[tr]);rng.shuffle(groups);selected.extend(groups[:max(1,int(np.ceil(len(groups)*fraction)))])
                sub=tr[np.isin(df.duplicate_group.to_numpy()[tr],selected)]
                if plan['split_mode']=='group' and set(df.duplicate_group.to_numpy()[sub]) & set(df.duplicate_group.to_numpy()[te]):raise ValueError('GROUP_LEAKAGE')
                pipe.fit(x[sub],y[sub]);train=np.asarray(pipe.predict(x[sub])).reshape(-1);val=np.asarray(pipe.predict(x[te])).reshape(-1)
                metric=balanced_accuracy_score if task=='classification' else lambda a,b: float(np.sqrt(mean_squared_error(a,b)))
                rows.append({'model':name,'repeat':r,'fold':fold,'train_fraction':fraction,'train_samples':len(sub),'train_metric':float(metric(y[sub],train)),'validation_metric':float(metric(y[te],val)),'metric':'balanced_accuracy' if task=='classification' else 'RMSE','selection_scope':'PARAMETERS_SELECTED_ON_FULL_OUTER_TRAIN_DESCRIPTIVE'})
    result=pd.DataFrame(rows);result.to_csv(root/'learning_curve.csv',index=False)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for name,part in result.groupby('model'):
        mean=part.groupby('train_fraction')[['train_metric','validation_metric']].mean().reset_index();plt.figure();plt.plot(mean.train_fraction,mean.train_metric,marker='o',label='train');plt.plot(mean.train_fraction,mean.validation_metric,marker='o',label='outer validation');plt.legend();plt.xlabel('Outer training group fraction');plt.ylabel(part.metric.iloc[0]);plt.title('Exploratory learning curve');plt.tight_layout();plt.savefig(root/'figures'/(name+'_learning_curve.png'),dpi=300);plt.savefig(root/'figures'/(name+'_learning_curve.svg'));plt.close();mean.to_csv(root/'figures'/(name+'_learning_curve.csv'),index=False)
    return len(rows)
