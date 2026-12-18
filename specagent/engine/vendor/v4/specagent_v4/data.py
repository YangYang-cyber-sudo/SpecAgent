"""Strict feature/label packets; the search runner has no external-final label API."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .common import Blocked,read,bound,digest
from .numerical import axis_contract


@dataclass
class Data:
    X: np.ndarray
    y: np.ndarray
    ids: tuple
    groups: tuple
    axis: np.ndarray
    channels: tuple
    target: str
    unit: str
    synthetic: bool=False
    axis_segments: tuple=None

    def validate(self):
        if self.X.ndim!=2 or self.y.shape!=(len(self.X),) or len(self.ids)!=len(self.X) or len(self.groups)!=len(self.X) or len(set(self.ids))!=len(self.ids): raise Blocked('DATA_IDENTITY_OR_SHAPE')
        if not np.isfinite(self.X).all() or not np.isfinite(self.y).all() or any(not isinstance(v,str) or not v for v in self.ids+self.groups): raise Blocked('DATA_VALUES')
        axis_contract(self.axis,self.channels,self.channels,self.axis_segments)
        if self.X.shape[1]!=len(self.axis): raise Blocked('DATA_AXIS_SHAPE')
        groups={}
        for row,g in zip(self.X,self.groups):
            key=digest(row.tolist())
            if key in groups and groups[key]!=g: raise Blocked('EXACT_DUPLICATE_ACROSS_PHYSICAL_GROUPS')
            groups[key]=g

    def subset(self,ids):
        pos={s:i for i,s in enumerate(self.ids)}; ix=[pos[s] for s in ids]
        obj=Data(self.X[ix].copy(),self.y[ix].copy(),tuple(ids),tuple(self.groups[i] for i in ix),self.axis.copy(),self.channels,self.target,self.unit,self.synthetic,self.axis_segments)
        for a in (obj.X,obj.y,obj.axis): a.flags.writeable=False
        return obj


def group_folds(ids,groups,seed,k=3):
    # V4 external/synthetic rule only; NOT a substitute for Tecator's frozen folds.
    uniq=sorted(set(groups),key=lambda g:(digest(dict(rule='V4_EXTERNAL_INNER_V1',group=g,seed=int(seed))),g))
    if len(uniq)<k: raise Blocked('INSUFFICIENT_GROUPS')
    assigned={g:i%k for i,g in enumerate(uniq)}
    return [dict(train_ids=[s for s,g in zip(ids,groups) if assigned[g]!=f],validation_ids=[s for s,g in zip(ids,groups) if assigned[g]==f]) for f in range(k)]


def verify_cell(data,cell):
    gm=dict(zip(data.ids,data.groups)); universe=set(data.ids)
    train,valid=cell['train_ids'],cell['validation_ids']
    def partition(a,b,pop):
        if len(a)!=len(set(a)) or len(b)!=len(set(b)) or set(a)&set(b) or set(a)|set(b)!=pop or not a or not b: raise Blocked('PARTITION_MEMBERSHIP')
        if {gm[s] for s in a}&{gm[s] for s in b}: raise Blocked('GROUP_LEAKAGE')
    if valid: partition(train,valid,universe)
    elif list(train)!=list(data.ids): raise Blocked('EXTERNAL_FULL_TRAIN_ORDER')
    if len(cell['inner'])!=3: raise Blocked('INNER_FOLDS_MUST_BE_THREE')
    seen=[]
    for f in cell['inner']:
        partition(f['train_ids'],f['validation_ids'],set(train)); seen+=f['validation_ids']
    if len(seen)!=len(train) or set(seen)!=set(train): raise Blocked('INNER_OOF_COVERAGE')


def read_packet(task):
    keys={'schema','dataset_id','target','unit','reference_basis','rights_evidence','group_semantics','train','prediction_features','final_labels_sha256','seeds','exposure','source_provenance'}
    if set(task)!=keys or task['schema']!='v4_external_task_v1': raise Blocked('TASK_SCHEMA_NO_FINAL_LABEL_PATH_ALLOWED')
    for k in ('unit','reference_basis','group_semantics'):
        if not task[k] or 'UNVERIFIED' in task[k].upper(): raise Blocked('TASK_METADATA_UNVERIFIED:'+k)
    bound(task['rights_evidence'])
    if task['seeds']!=[42,43,44]: raise Blocked('FROZEN_EXTERNAL_SEEDS')
    with np.load(bound(task['train']),allow_pickle=False) as a:
        if set(a.files)!={'X','y','sample_ids','group_ids','axis','channel_ids'}: raise Blocked('TRAIN_PACKET_SCHEMA')
        data=Data(a['X'].copy(),a['y'].copy(),tuple(a['sample_ids'].tolist()),tuple(a['group_ids'].tolist()),a['axis'].copy(),tuple(a['channel_ids'].tolist()),task['target'],task['unit'],
            task['exposure']=='SYNTHETIC_TEST_ONLY' and task['dataset_id'].startswith('FIXTURE_'))
    data.validate()
    with np.load(bound(task['prediction_features']),allow_pickle=False) as a:
        if set(a.files)!={'X','sample_ids','group_ids','axis','channel_ids'}: raise Blocked('PREDICTION_PACKET_MUST_NOT_CONTAIN_LABELS')
        query=dict(X=a['X'].copy(),ids=tuple(a['sample_ids'].tolist()),groups=tuple(a['group_ids'].tolist()))
        if not np.array_equal(a['axis'],data.axis) or list(a['channel_ids'])!=list(data.channels): raise Blocked('QUERY_AXIS_DRIFT')
    if query['X'].shape!=(len(query['ids']),len(data.axis)) or len(query['groups'])!=len(query['ids']) or len(set(query['ids']))!=len(query['ids']) or set(query['ids'])&set(data.ids) or set(query['groups'])&set(data.groups) or not np.isfinite(query['X']).all(): raise Blocked('QUERY_GROUP_OR_SHAPE')
    train_rows={digest(x.tolist()) for x in data.X}
    if any(digest(x.tolist()) in train_rows for x in query['X']): raise Blocked('TRAIN_FINAL_EXACT_DUPLICATE')
    cells=[dict(seed=s,fold=0,train_ids=list(data.ids),validation_ids=[],inner=group_folds(data.ids,data.groups,s+1000)) for s in task['seeds']]
    for c in cells: verify_cell(data,c)
    return data,cells,query


def load_task(task,reused):
    if task.get('schema')=='v4_external_task_v1': return read_packet(task)
    if task!={'schema':'v4_tecator_task_v1','dataset_id':'DS02_Tecator','population':'tecator_canonical_193','target':'Fat','unit':'percent','exposure':'RETROSPECTIVE_DEVELOPMENT_NOT_FINAL'}: raise Blocked('TECATOR_TASK_CONTRACT')
    b=reused.binding
    for v in b['tecator_base_files'].values(): bound(v)
    from run_matched import load_data
    from nested_driver import verify_data
    from runtime import load_accepted_independent_folds,verify_baseline_inner
    old=load_data(b['tecator_base_plan']); split=read(bound(b['tecator_base_files']['split_snapshot']))
    cells=verify_data(old,split)
    fn=load_accepted_independent_folds(b['accepted_splitter'])
    verify_baseline_inner(old,cells,independent_folds=fn,function_source=b['accepted_splitter'])
    data=Data(old.X.copy(),old.y.copy(),tuple(old.sample_ids),tuple(old.groups),old.axis.copy(),tuple(old.provenance['channel_ids']),old.target,'percent')
    data.validate()
    # Read-only native outer membership AND order verification.
    for s in (42,43,44):
        expected=fn(list(data.groups),s,5)
        for outer in expected:
            c=next(c for c in cells if c['seed']==s and c['fold']==outer['fold'])
            if c['train_ids']!=[data.ids[int(i)] for i in outer['train']] or c['validation_ids']!=[data.ids[int(i)] for i in outer['validation']]: raise Blocked('FROZEN_OUTER_IDENTITY_MISMATCH')
    return data,cells,None


def synthetic(n=60,p=41):
    rng=np.random.RandomState(72019); axis=np.linspace(850,1050,p); z=(axis-950)/100
    u=rng.uniform(.3,2.,(n,3)); X=u[:,0,None]*np.exp(-4*z*z)+u[:,1,None]*z+u[:,2,None]+rng.normal(0,.02,(n,p))
    y=4*u[:,0]+3*u[:,2]+rng.normal(0,.03,n)
    data=Data(X,y,tuple('s%03d'%i for i in range(n)),tuple('g%03d'%i for i in range(n)),axis,tuple('nm_%d'%i for i in range(p)),'artificial','arbitrary_units',True)
    outer=group_folds(data.ids,data.groups,42,5)[0]
    train=data.subset(outer['train_ids'])
    c=dict(outer,seed=42,fold=1,inner=group_folds(train.ids,train.groups,1042))
    data.validate(); verify_cell(data,c); return data,c
