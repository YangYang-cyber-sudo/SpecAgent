"""Deterministic structural audit; no language model and no new fitting."""
import math,re

def review(record):
    issues=[]
    def fail(code,detail):issues.append({'code':code,'detail':detail})
    d=record.get('diagnosis',{});model=record.get('model',{});result=record.get('result',{});reasoning=record.get('reasoning',{});fig=record.get('figure',{})
    if d.get('channels')!=700 or d.get('axis_status')!='MATCHED' or d.get('finite') is not True:fail('INPUT_INVALID','700-channel, finite, bound axis required')
    if d.get('n_samples')==1 and d.get('constant_channels') is not None:fail('SINGLE_SAMPLE_CONSTANT_CHANNELS_UNDEFINED','across-sample constancy cannot be calculated for one sample')
    preview=record.get('scope')=='RESEARCH_PREVIEW_UNVALIDATED'
    if preview:
        if d.get('source_status')!='PROFILE_COMPATIBLE_CANDIDATE' or d.get('representation_status')!='PROBABLE_ABSORBANCE_LIKE_AS_STORED_NOT_VERIFIED' or record.get('ood',{}).get('status')!='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS':fail('PREVIEW_PROFILE_OR_OOD_UNVERIFIED','preview requires compatible profile and heuristic OOD pass')
    elif d.get('source_status')!='VERIFIED' or d.get('representation_status')!='VERIFIED':fail('INPUT_IDENTITY_UNVERIFIED','source and representation require evidence')
    if model.get('model_sha256')!=model.get('expected_model_sha256') or model.get('expected_model_sha256') in (None,'UNKNOWN','NOT_YET_FITTED',''):fail('MODEL_SHA_MISMATCH','model asset hash differs or is unverified')
    if model.get('preprocessing_sha256')!=model.get('expected_preprocessing_sha256') or model.get('expected_preprocessing_sha256') in (None,'UNKNOWN','NOT_YET_FITTED',''):fail('PREPROCESSING_MISMATCH','preprocessing must match model')
    if model.get('authorized') is not True:fail('MODEL_EXECUTION_UNAUTHORIZED','prediction or fit has no authorization')
    if result.get('predict_called') is not True:fail('NO_REAL_PREDICTION_RECEIPT','result lacks a recorded model call')
    val=result.get('prediction')
    if not isinstance(val,(int,float)) or isinstance(val,bool) or not math.isfinite(val):fail('PREDICTION_NONFINITE_OR_MISSING','prediction is not finite')
    if result.get('formal_concentration_claim') and (result.get('unit') in (None,'UNKNOWN') or result.get('basis') in (None,'UNKNOWN')):fail('FORMAL_UNIT_OR_BASIS_UNKNOWN','formal concentration lacks unit or basis evidence')
    if result.get('contribution_claim') and (not result.get('contribution_model_sha256') or result.get('contribution_model_sha256')!=model.get('model_sha256')):fail('CONTRIBUTION_MODEL_UNBOUND','contribution does not bind current model')
    if result.get('chemical_identification_claim') and not result.get('chemical_identification_verified'):fail('CHEMICAL_IDENTIFICATION_UNSUPPORTED','literature associations do not identify molecules')
    if result.get('literature_claim') and not result.get('literature_source'):fail('LITERATURE_EVIDENCE_MISSING','chemical association has no reference')
    if fig.get('oof_plot_claim') and (not fig.get('oof_data_sha256') or fig.get('oof_data_sha256')!=fig.get('prediction_data_sha256')):fail('OOF_FIGURE_DATA_MISMATCH','plot data must bind OOF prediction rows')
    for claim in reasoning.get('claims',[]):
        field=claim.get('field');value=claim.get('value')
        if field not in d:fail('UNKNOWN_DIAGNOSTIC_FIELD',str(field))
        elif type(value) is not type(d[field]) or value!=d[field]:fail('CONTRADICTS_DIAGNOSTIC_FIELD',str(field))
    text=str(reasoning.get('text',''))
    if d.get('n_samples')==1 and re.search(r'700\s*[/／]\s*700|all\s+700\s+channels\s+(?:are\s+)?constant|700\s*个?通道(?:均|全|都)?恒定',text,re.I):fail('FALSE_SINGLE_SAMPLE_ALL_CHANNELS_CONSTANT','one sample cannot establish cross-sample constancy')
    if reasoning.get('action')=='STOP':
        stops={'STOP_SUCCESS':('all_targets_complete',True),'ABSTAIN_NO_COMPATIBLE_MODEL':('no_compatible_model',True),'ABSTAIN_INPUT_INVALID':('input_invalid',True),'STOP_BUDGET_EXHAUSTED':('budget_exhausted',True),'ABSTAIN_INSUFFICIENT_EVIDENCE':('evidence_sufficient',False)}
        expected=stops.get(reasoning.get('stop_reason'));e=reasoning.get('stop_evidence')
        if expected is None or type(e) is not dict or e!={'field':expected[0],'value':expected[1]} or type(d.get(expected[0])) is not bool or d[expected[0]]!=expected[1]:fail('STOP_REASON_NOT_GROUNDED','STOP requires matching independent structured evidence')
    return {'accepted':not issues,'issues':issues,'scope':'STRUCTURED_CHECK_NOT_FULL_LANGUAGE_SEMANTIC_VERIFICATION'}

def feedback_loop(first,revise):
    """One deterministic feedback handoff; caller owns any LLM/tool cost and execution."""
    review1=review(first);events=[{'role':'CRITIC','review':review1}]
    if review1['accepted']:return {'status':'ACCEPT','events':events}
    events.append({'role':'ORCHESTRATOR','feedback':review1['issues']})
    revised=revise(review1['issues'])
    if revised is None:return {'status':'ABSTAIN_CRITIC_REJECTION','events':events}
    review2=review(revised);events.append({'role':'CRITIC','review':review2})
    return {'status':'ACCEPT' if review2['accepted'] else 'ABSTAIN_CRITIC_REJECTION','events':events}
