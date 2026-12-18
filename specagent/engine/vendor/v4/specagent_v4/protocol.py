import json
from .common import Blocked
from .space import MODELS

PROMPT='''You are SpecAgent's bounded scientific SEARCH planner. Return one JSON, no hidden reasoning.
Schema: {"schema":"scientific_stage_v4","request_id":"COPY_ID","family_priority":[0,1,2,3,4,5],
"focus_families":[0,1],"focus_models":["SVR_RBF","KRR_RBF"],"allocation":"BALANCED",
"hypothesis_id":"BASELINE","control_family":0,"treatment_family":4,
"evidence_refs":["COPY_AVAILABLE_REF"],"reason":"concise operational reason"}.
Select legal supplied family/model options only. Priority is a permutation; focus has two distinct entries.
Hypothesis: NEUTRAL, SCATTER, BASELINE, NOISE, DERIVATIVE or ORDER.
Allocation: BALANCED, DEPTH or UNCERTAINTY. Control/treatment are different family indices.
Python enforces budgets, initial coverage, paired contrasts, continuous parameters, CV and best selection.
Use current TRAIN evidence only. Diagnostic proxies are hypotheses, not chemical truth. Negative inner
contrasts must change your later priority or be explicitly acknowledged; do not invent metrics or tools.
When diagnostics are unavailable, do not claim measured optical evidence. Never request outer/test truth.
Do not accept/stop early or produce a candidate parameter JSON. No historical champion or score constants.'''


def validate_plan(raw,payload,parsed=False):
    if parsed: d=raw
    else:
        def pairs(items):
            v={}
            for k,x in items:
                if k in v: raise Blocked('DUPLICATE_PLAN_KEY')
                v[k]=x
            return v
        try: d=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda v:(_ for _ in ()).throw(Blocked('NONFINITE_PLAN')))
        except (ValueError,TypeError) as exc: raise Blocked('INVALID_PLAN_JSON:'+str(exc))
    required={'schema','request_id','family_priority','focus_families','focus_models','allocation','hypothesis_id','control_family','treatment_family','evidence_refs','reason'}
    if not isinstance(d,dict) or set(d)!=required or d['schema']!='scientific_stage_v4' or d['request_id']!=payload['request_id']: raise Blocked('STAGE_SCHEMA')
    for key,n in (('family_priority',6),('focus_families',2)):
        if not isinstance(d[key],list) or len(d[key])!=n or len(set(d[key]))!=n or any(type(v) is not int or not 0<=v<6 for v in d[key]): raise Blocked('FAMILY_OPTION')
    if not isinstance(d['focus_models'],list) or len(d['focus_models'])!=2 or len(set(d['focus_models']))!=2 or any(v not in MODELS for v in d['focus_models']): raise Blocked('MODEL_OPTION')
    if d['allocation'] not in ('BALANCED','DEPTH','UNCERTAINTY') or d['hypothesis_id'] not in ('NEUTRAL','SCATTER','BASELINE','NOISE','DERIVATIVE','ORDER'): raise Blocked('PLAN_ENUM')
    if any(type(d[k]) is not int or not 0<=d[k]<6 for k in ('control_family','treatment_family')) or d['control_family']==d['treatment_family']: raise Blocked('PAIR_OPTION')
    if not isinstance(d['evidence_refs'],list) or not d['evidence_refs'] or any(v not in payload['available_evidence_refs'] for v in d['evidence_refs']): raise Blocked('EVIDENCE_REFERENCE')
    if not isinstance(d['reason'],str) or not 1<=len(d['reason'])<=600: raise Blocked('REASON_LENGTH')
    return d


def stage_count(K,static=False): return 1 if static else 1+(K-18+5)//6
