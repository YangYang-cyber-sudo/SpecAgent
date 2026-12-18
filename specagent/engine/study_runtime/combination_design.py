"""LLM-selected executable strata, not extra candidates or hidden observations."""
import math
from .common import Blocked,clone,digest
from .scientific_plan import validate_plan,default_plan

SCHEMA='REPRESENTATIVE_COMBINATIONS_V1'
SAMPLING='MIDPOINT_THEN_ORIGINAL_OPTIMIZER'


def representation(c):
    return dict(model=c['model'],pipeline=c['preprocessing'],sg=c['sg'],feature=c['feature'])


def validate_design(value,parent,domain,records):
    if value is None:return None
    if type(value) is not dict or set(value)!={'schema','sampling','strata'} or value['schema']!=SCHEMA or value['sampling']!=SAMPLING:
        raise Blocked('COMPARISON_DESIGN_SCHEMA')
    plans=value['strata']
    if type(plans) is not list or not 1<=len(plans)<=12:raise Blocked('COMPARISON_STRATA_COUNT')
    validate_plan(parent,domain,records)
    total=0;keys=set()
    for p in plans:
        validate_plan(p,domain,records)
        if len(p['models'])!=1 or len(p['pipeline_ids'])!=1 or len(p['features']['kinds'])!=1:
            raise Blocked('STRATUM_ONE_MODEL_PIPELINE_FEATURE')
        if p['features']['kinds']==['PCA'] and len(p['features']['pca_components'])!=1:raise Blocked('STRATUM_ONE_PCA')
        if 'SG' in p['pipeline_ids'][0] and (len(p['sg']['window_choices'])!=1 or len(p['sg']['polyorder_choices'])!=1):
            raise Blocked('STRATUM_ONE_SG')
        if not 1<=p['budget']['candidate_count']<=3:raise Blocked('STRATUM_BUDGET_1_TO_3')
        for field in ('models','pipeline_ids'):
            if not set(p[field])<=set(parent[field]):raise Blocked('STRATUM_OUTSIDE_PARENT')
        for field in ('window_choices','polyorder_choices'):
            if not set(p['sg'][field])<=set(parent['sg'][field]):raise Blocked('STRATUM_SG_OUTSIDE_PARENT')
        for field in ('kinds','pca_components'):
            if not set(p['features'][field])<=set(parent['features'][field]):raise Blocked('STRATUM_FEATURE_OUTSIDE_PARENT')
        m=p['models'][0]
        for name,b in p['parameter_bounds'][m].items():
            outer=parent['parameter_bounds'][m][name]
            if (m=='GPR' and name=='kernel'):
                if not set(b)<=set(outer):raise Blocked('STRATUM_PARAMETER_OUTSIDE_PARENT')
            elif not outer[0]<=b[0]<=b[1]<=outer[1]:raise Blocked('STRATUM_PARAMETER_OUTSIDE_PARENT')
        if p['optimizer']!=parent['optimizer'] or p['acquisition']!=parent['acquisition'] or p['search']!=parent['search']:
            raise Blocked('STRATUM_TOOL_OR_SEARCH_MISMATCH')
        feature=dict(kind=p['features']['kinds'][0])
        if feature['kind']=='PCA':feature['n_components']=p['features']['pca_components'][0]
        key=digest(dict(model=m,pipeline=p['pipeline_ids'][0],sg=p['sg'] if 'SG' in p['pipeline_ids'][0] else None,
            feature=feature))
        if key in keys:raise Blocked('DUPLICATE_COMPARISON_STRATUM')
        keys.add(key);total+=p['budget']['candidate_count']
    if total!=parent['budget']['candidate_count'] or total>24-len(records):raise Blocked('COMPARISON_TOTAL_BUDGET')
    # The Agent chooses representations and ranges. It cannot describe an initial
    # all-family comparison while omitting a family from the executable schedule.
    if not records and set(m for p in plans for m in p['models'])!=set(domain.catalogue):
        raise Blocked('INITIAL_COMPARISON_REQUIRES_ALL_ADMITTED_MODELS')
    return clone(value)


def active(cursor):
    design=cursor.get('comparison_design')
    if not design:return None
    slot=cursor['slot'];end=0
    for i,p in enumerate(design['strata']):
        start=end;end+=p['budget']['candidate_count']
        if slot<end:return dict(index=i,offset=slot-start,plan=p)
    return None


def summary(rows,domain,family_summary):
    """Prefix-only measurements. Sampled ranges are NOT continuous-space coverage."""
    space=default_plan(domain);groups={}
    for r in rows:groups.setdefault(digest(representation(r['candidate'])),[]).append(r)
    result=[]
    for key,part in groups.items():
        valid=[r for r in part if r['status']=='VALID'];best=min(valid,key=lambda r:r['pooled_rmse'],default=None)
        params=space['parameter_bounds'][part[0]['candidate']['model']];coverage={}
        for name,limits in params.items():
            values=[r['candidate']['params'][name] for r in part]
            if name=='kernel':coverage[name]=dict(observed=sorted(set(values)),legal=limits);continue
            numeric=[float(v) for v in values];log=name!='n_components' and limits[0]>0
            f=math.log10 if log else float
            span=(f(max(numeric))-f(min(numeric)))/(f(limits[1])-f(limits[0])) if limits[1]>limits[0] else 0.
            coverage[name]=dict(observed_min=min(numeric),observed_max=max(numeric),registry_span_fraction=span,
                coordinate='log10' if log else 'linear',interpretation='OBSERVED_RANGE_ONLY;NOT_SPACE_EXHAUSTION')
        previous=min((r['pooled_rmse'] for r in valid[:-1]),default=None)
        latest=max(0.,previous-valid[-1]['pooled_rmse']) if previous is not None else None
        result.append(dict(combination_id=key,representation=representation(part[0]['candidate']),attempts=len(part),valid_attempts=len(valid),
            best_inner_RMSE=best['pooled_rmse'] if best else None,best_candidate_id=best['candidate_id'] if best else None,
            last_index=part[-1]['index'],last_improvement=latest,parameter_observations=coverage,
            joint_parameter_points=len({digest(r['candidate']['params']) for r in part}),
            validation_stability=best.get('validation_stability') if best else None,
            further_gain='UNKNOWN;NO_UNMEASURED_RMSE',
            opportunity='MEASURED_IMPROVEMENT_CAN_JUSTIFY_LOCAL_TEST' if latest and latest>0 else 'SPARSE_COMBINATION_NOT_EXCLUDED' if len(part)<3 else 'REQUIRES_NEW_TESTABLE_HYPOTHESIS'))
    for f in family_summary:
        part=[g for g in result if g['representation']['model']==f['model_family']]
        f['representation_evidence']=dict(observed_combinations=len(part),replicated_combinations=sum(g['attempts']>=2 for g in part),
            untested_combinations='UNKNOWN_PERFORMANCE',family_ceiling='NOT_ESTABLISHED',
            comparability='CONFIGURATION_CONDITIONAL;DIFFERENT_PIPELINES_OR_PARAMETERS_ARE_NOT_MATCHED_FAMILY_TESTS')
        if f['attempts']<=2:
            f['potential_for_further_search']='INSUFFICIENT_COMPARABLE_REPRESENTATION_AND_PARAMETER_EXPLORATION'
            f['resource_recommendation']='RETAIN_REPRESENTATIVE_TEST_OPPORTUNITY;NO_FAMILY_EXCLUSION'
    # Bounded representatives: each family's best combination, global top four,
    # and the two most recently tested combinations. All others remain archived.
    ids=set()
    for model in domain.catalogue:
        part=[g for g in result if g['representation']['model']==model and g['best_inner_RMSE'] is not None]
        if part:ids.add(min(part,key=lambda g:g['best_inner_RMSE'])['combination_id'])
    ids.update(g['combination_id'] for g in sorted(result,key=lambda g:g['best_inner_RMSE'] if g['best_inner_RMSE'] is not None else math.inf)[:4])
    ids.update(g['combination_id'] for g in sorted(result,key=lambda g:g['last_index'])[-2:])
    return dict(observed_combination_count=len(result),combinations=[g for g in result if g['combination_id'] in ids],
        omitted_count=len(result)-len(ids),measurement_scope='CURRENT_COMMITTED_PREFIX_ONLY',
        family_potential_not_inferred_from_two_poor_points=True)
