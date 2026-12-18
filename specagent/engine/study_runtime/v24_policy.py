"""Training-side recipe risks, explicit objectives and limited family coverage."""
import numpy as np
from .common import Blocked,clone,digest,read,write,sha,REUSED
from specagent_v4.engine import Session
from specagent_v4.common import metrics


def options(dataset,overrides=None):
    o=dict(schema='V24_OPTIONS_V1',selection='RECIPE_BALANCED_SOFT_V1' if dataset=='MELAMINE_TURBIDITY' else 'POOLED_RMSE_V1',
        family_floor=2 if dataset=='TECATOR_NIT_215' else 1 if dataset in ('MELAMINE_TURBIDITY','OSSL_VISNIR_CLAY_ICRAF_V12') else 0,device='cpu',auxiliary=None)
    if overrides is not None:
        if set(overrides)!=set(o):raise Blocked('V24_OPTIONS_KEYS')
        o=clone(overrides)
    if o['schema']!='V24_OPTIONS_V1' or o['selection'] not in ('RECIPE_BALANCED_SOFT_V1','POOLED_RMSE_V1') or \
            (o['selection']!='POOLED_RMSE_V1' and dataset!='MELAMINE_TURBIDITY') or \
            type(o['family_floor']) is not int or o['family_floor'] not in (0,1,2) or \
            (o['family_floor'] and dataset not in ('TECATOR_NIT_215','MELAMINE_TURBIDITY','OSSL_VISNIR_CLAY_ICRAF_V12')) or \
            (o['family_floor']==2 and dataset!='TECATOR_NIT_215') or \
            (o['device']!='cpu' and not (type(o['device']) is str and o['device'].startswith('cuda:') and o['device'][5:].isdigit())):
        raise Blocked('V24_POLICY_NOT_REGISTERED')
    if o['auxiliary'] is not None and (dataset!='OSSL_VISNIR_CLAY_ICRAF_V12' or set(o['auxiliary'])!={'path','sha256'}):raise Blocked('V24_AUX_SCOPE')
    return o


def assert_recipe_inner(data,cell,dataset):
    if dataset!='MELAMINE_TURBIDITY':return
    groups=set(data.groups)
    if len(groups)!=3 or not groups<=set(('R562','R568','R861','R862')):raise Blocked('RECIPE_LABELS_REQUIRED_NOT_SAMPLE_IDS')
    gm=dict(zip(data.ids,data.groups));seen=[]
    for f in cell['inner']:
        valid={gm[s] for s in f['validation_ids']};train={gm[s] for s in f['train_ids']}
        if len(valid)!=1 or len(train)!=2 or train&valid or train|valid!=groups:raise Blocked('MELAMINE_INNER_NOT_LEAVE_ONE_RECIPE_OUT')
        seen+=list(valid)
    if len(seen)!=3 or set(seen)!=groups:raise Blocked('RECIPE_OOF_COVERAGE')


def objective(rows,data,selection):
    if selection not in ('RECIPE_BALANCED_SOFT_V1','POOLED_RMSE_V1'):raise Blocked('UNREGISTERED_SELECTION_OBJECTIVE')
    if len(rows)!=len(data.ids) or len({r['sample_id'] for r in rows})!=len(rows) or {r['sample_id'] for r in rows}!=set(data.ids):raise Blocked('SELECTION_OOF_IDENTITIES')
    pos={s:i for i,s in enumerate(data.ids)}
    if any(r['y_true']!=float(data.y[pos[r['sample_id']]]) for r in rows):raise Blocked('SELECTION_TRAIN_TARGET_DRIFT')
    pooled=metrics([r['y_true'] for r in rows],[r['y_pred'] for r in rows]);score=pooled['RMSE'];groups=[]
    if selection=='RECIPE_BALANCED_SOFT_V1':
        gm=dict(zip(data.ids,data.groups))
        for g in sorted(set(data.groups)):
            part=[r for r in rows if gm[r['sample_id']]==g]
            groups.append(dict(recipe=g,**metrics([r['y_true'] for r in part],[r['y_pred'] for r in part])))
        if len(groups)!=3 or any(v['n']<2 for v in groups):raise Blocked('NOT_RELIABLE_RECIPE_GROUPS')
        errors=np.array([v['RMSE'] for v in groups]);bias=np.array([v['BIAS'] for v in groups]);mean=float(errors.mean())
        dispersion=float(1.4826*np.median(abs(errors-np.median(errors))))
        bias_spread=float(1.4826*np.median(abs(bias-np.median(bias))))
        # Equal-recipe average + bounded soft risk. No one-group hard veto, no
        # post-hoc threshold inferred from observed outer scores, no bias correction.
        balanced=.5*mean+.5*float(np.sqrt(np.mean(errors**2)))
        score=balanced+.15*min(dispersion,mean)+.10*min(float(errors.max()-np.median(errors)),mean)+.10*min(bias_spread,mean)
    return dict(schema='V24_SELECTION_EVIDENCE_V1',policy=selection,score=float(score),pooled=pooled,groups=groups,
        mean_recipe_RMSE=float(np.mean([v['RMSE'] for v in groups])) if groups else None,
        worst_recipe_RMSE=max(v['RMSE'] for v in groups) if groups else None,
        group_RMSE_sd=float(np.std([v['RMSE'] for v in groups])) if groups else None,
        bias_range=float(np.ptp([v['BIAS'] for v in groups])) if groups else None,
        outer_feedback_used=False,interpretation='TRAIN_INNER_SELECTION_NOT_GENERALIZATION')


class PolicyGuard(REUSED.Guard):
    def __init__(self,root,data,policy):
        super().__init__(authorised_provenance=('train_inner_cv',));self.root=root;self.data=data;self.policy=policy
    def record_evaluation(self,candidate_id,state,score,*,provenance,detail=None):
        detail=clone(detail or {})
        if state=='VALID':
            folders=[p.parent for p in self.root.glob('candidate_*/candidate.json') if read(p)['candidate_id']==candidate_id]
            if len(folders)!=1:raise Blocked('SELECTION_CANDIDATE_FOLDER')
            p=folders[0];pred=p/'inner_predictions.json'
            if sha(pred)!=detail['inner_predictions_sha256']:raise Blocked('SELECTION_OOF_HASH')
            value=objective(read(pred),self.data,self.policy)
            if score not in (value['score'],value['pooled']['RMSE']):raise Blocked('SELECTION_SCORE_DRIFT')
            path=p/'selection_evidence.json'
            if path.exists():
                if read(path)!=value:raise Blocked('SELECTION_EVIDENCE_DRIFT')
            else:write(path,value)
            detail.update(selection_policy=self.policy,selection_evidence_sha256=sha(path),raw_pooled_RMSE=value['pooled']['RMSE'])
            score=value['score']
        return super().record_evaluation(candidate_id,state,score,provenance=provenance,detail=detail)


class V24Session(Session):
    def __init__(self,training,cell,root,K,reused,policy):
        super().__init__(training,cell,root,K,reused)
        self.guard=PolicyGuard(root,training,policy);self.selection_policy=policy
    def selection(self,record):
        i=self.records.index(record);p=self.root/('candidate_%03d'%i)/'selection_evidence.json'
        value=read(p)
        if value!=objective(read(p.with_name('inner_predictions.json')),self.training,self.selection_policy):raise Blocked('SELECTION_REPLAY_DRIFT')
        return value
    def seal(self,reason):
        valid=[r for r in self.records if r['status']=='VALID']
        if not valid:raise Blocked('NO_VALID_MODEL')
        if hasattr(self,'active_selection'):
            from .adaptive import ranked_records
            selected=ranked_records(self)[0]
        else:
            selected=min(valid,key=lambda r:(self.selection(r)['score'],self.records.index(r)))
            if self.guard.selected_candidate_id()!=selected['candidate_id']:raise Blocked('GUARD_SELECTION_OBJECTIVE_MISMATCH')
        seal=dict(candidate=selected['candidate'],inner_RMSE=selected['inner_metrics']['RMSE'],
            selection_policy=self.selection_policy,selection_score=self.selection(selected)['score'],
            raw_pooled_champion=min(valid,key=lambda r:r['inner_metrics']['RMSE'])['candidate_id'],
            training_ids=list(self.training.ids),inner_sha256=digest(self.inner),records_sha256=digest(self.records),
            guard_state=self.guard.state(),guard_ledger=[v.as_dict() for v in self.guard.ledger()],
            stop_reason=reason,coverage=self.coverage(),outer_feedback_used=False,automatic_promotion=False)
        if hasattr(self,'active_selection'):
            seal.update(selection_policy=clone(self.active_selection),selection_score=None,
                selection_evidence=self.selection(selected),numerical_guard_preserved=True,
                ranked_candidate_ids=[r['candidate_id'] for r in ranked_records(self)])
        seal['selection_sha256']=digest(seal);write(self.root/'candidate_ledger.json',self.records);write(self.root/'selection_seal.json',seal);return seal


def surrogate_records(state):
    result=clone(state.engine.records)
    if 'adaptive_options' in state.contract:return result # Stationary measured pooled objective, not a moving band.
    if not hasattr(state.engine,'selection'):return result
    for actual,copy in zip(state.engine.records,result):
        if actual['status']=='VALID':copy['inner_metrics']['RMSE']=state.engine.selection(actual)['score']
    return result  # Temporary objective adapter, never written as measured RMSE.


def exploration_model(state):
    if 'adaptive_options' in state.contract:
        from .adaptive import reserved_family
        from .scientific_plan import default_plan
        reservation=reserved_family(state,(state.cursor or {}).get('plan') or default_plan(state.engine.domain))
        return reservation['model'] if reservation else None
    floor=state.contract['v24_options']['family_floor'];n=len(state.engine.records)
    target=1 if 4<=n<12 else floor if 12<=n<16 else 0
    counts={m:sum(r['candidate']['model']==m for r in state.engine.records) for m in state.engine.domain.catalogue}
    missing=[m for m,v in counts.items() if v<target]
    return min(missing,key=lambda m:(counts[m],list(counts).index(m))) if missing and floor else None
