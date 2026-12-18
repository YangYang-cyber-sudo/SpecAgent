"""JSON Schema derived from the same legal registry used by Python validation."""
from .scientific_plan import default_plan
from .controlled_domain import MODELS_V2,PIPELINES
from .v24_registry import EXTRA


def schema(domain):
    pair=lambda lo,hi,integer=False:dict(type='array',minItems=2,maxItems=2,items=dict(type='integer' if integer else 'number',minimum=lo,maximum=hi))
    options=lambda values:dict(type='array',minItems=1,uniqueItems=True,items={'enum':list(values)})
    obj=lambda properties,required=None:dict(type='object',additionalProperties=False,properties=properties,required=list(properties) if required is None else required)
    params={}
    for model,bounds in default_plan(domain)['parameter_bounds'].items():
        params[model]=obj({k:options(v) if model=='GPR' and k=='kernel' else pair(v[0],v[1],model=='PLSR' or (model in EXTRA and EXTRA[model][k][2] in ('int','odd'))) for k,v in bounds.items()})
    return obj(dict(schema={'const':'SCIENTIFIC_SEARCH_PLAN_V2'},optimizer={'enum':['BO_GP_EI','SOBOL_QUASI_RANDOM']},pipeline_ids=options(PIPELINES),models=options(domain.catalogue),
        sg=obj(dict(window_choices=options(domain.windows),polyorder_choices=options([2,3]))),
        features=obj(dict(kinds=options(['NONE','PCA']),pca_components=dict(type='array',uniqueItems=True,items={'enum':domain.pcs}))),
        parameter_bounds=obj(params,[]),search=obj(dict(mode={'enum':['GLOBAL','LOCAL']},anchor_candidate_id={'type':['string','null']},
            radius_fraction=dict(type='number',minimum=.01,maximum=.5))),
        budget=obj(dict(candidate_count=dict(type='integer',minimum=1,maximum=getattr(domain,'max_batch_candidates',4)))),
        acquisition=obj(dict(uncertainty_weight={'enum':[0.,.05,.2]})),empty_pool_action={'const':'GLOBAL_WITH_RECEIPT'}))
