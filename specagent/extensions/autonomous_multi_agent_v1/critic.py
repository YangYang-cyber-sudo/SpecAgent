"""Deterministic checks of training-side receipts; never consume query truth."""
import math
import json
import re
import statistics

def diagnose(axis, spectra, unit, axis_binding):
    if not isinstance(axis,(list,tuple)) or len(axis)<3 or not spectra:raise ValueError('SPECTRUM_OR_AXIS_MISSING')
    if any(not math.isfinite(float(x)) for x in axis) or any(float(a)>=float(b) for a,b in zip(axis,axis[1:])):
        raise ValueError('INVALID_SPECTRAL_AXIS')
    for row in spectra:
        if len(row)!=len(axis) or any(not math.isfinite(float(x)) for x in row):raise ValueError('SPECTRUM_MISSING_OR_NONFINITE')
        if max(row)-min(row)<=1e-12:raise ValueError('CONSTANT_SPECTRUM')
    return {'status':'PASS_DESCRIPTIVE','n_samples':len(spectra),'channels':len(axis),
            'axis_unit':unit,'axis_binding':'VERIFIED' if axis_binding else 'UNVERIFIED',
            'constant_channels':None if len(spectra)<2 else sum(statistics.pstdev(col)<1e-12 for col in zip(*spectra)),
            'constant_channels_status':'UNDEFINED_FOR_SINGLE_SAMPLE' if len(spectra)<2 else 'DEFINED_ACROSS_SAMPLES',
            'constant_spectrum_samples':sum(max(row)-min(row)<1e-12 for row in spectra),
            'chemical_identity':'UNKNOWN','spectral_representation':'USER_DECLARED_NOT_IDENTIFIED'}

def review_decision(decision,evidence):
    """Check explicit claims plus a narrow, documented single-sample contradiction guard."""
    issues=[];structured=None
    try:structured=json.loads(decision['rationale'])
    except (ValueError,TypeError,KeyError):issues.append('STRUCTURED_RATIONALE_REQUIRED')
    if type(structured) is not dict or set(structured)!={'explanation','claims','stop_reason'}:
        issues.append('RATIONALE_SCHEMA_INVALID');structured={}
    claims=structured.get('claims')
    if not isinstance(structured.get('explanation'),str) or not structured['explanation'].strip():issues.append('EXPLANATION_REQUIRED')
    if type(claims) is not list or len(claims)>6:issues.append('CLAIMS_INVALID');claims=[]
    if not claims:issues.append('EVIDENCE_CLAIM_REQUIRED')
    checked={}
    for item in claims:
        if type(item) is not dict or set(item)!={'field','value'} or not isinstance(item['field'],str):issues.append('CLAIM_SCHEMA_INVALID');continue
        key=item['field'];v=item['value']
        if key not in evidence:issues.append('UNKNOWN_DIAGNOSTIC_FIELD:'+key);continue
        actual=evidence[key]
        if type(v) is not type(actual) or v!=actual:issues.append('CONTRADICTS_EVIDENCE:'+key);continue
        checked[key]=v
    text='. '.join([str(decision.get(k,'')) for k in ('hypothesis','expected_effect','falsification')]+[str(structured.get('explanation','')),str(decision.get('review',{}).get('reason',''))])
    if evidence.get('n_samples')==1:
        pattern=r'(?:700\s*[/／]\s*700|700\s*(?:个|条)?\s*(?:通道|channels?)\s*(?:均|全|all|are)?\s*(?:恒定|不变|constant)|(?:所有|全部)\s*(?:700\s*个?)?\s*通道\s*(?:均|都|全)?\s*(?:恒定|不变)|all\s+(?:700\s+)?channels?\s+(?:are\s+)?constant)'
        for m in re.finditer(pattern,text,re.I):
            if not re.search(r'(?:not|no|非|不是|并非|不能|没有)\s*$',text[max(0,m.start()-10):m.start()],re.I):
                issues.append('FALSE_SINGLE_SAMPLE_ALL_CHANNELS_CONSTANT');break
    for m in re.finditer(r'high[ -]confidence|guaranteed?\s+(?:accuracy|generalization)|高置信度|保证泛化|统计保证',text,re.I):
        if not re.search(r'(?:not|no|non|cannot|does not|非|不是|并非|不能|无法|没有|不构成|并不代表|不等于|未经)[\w\s\u4e00-\u9fff]{0,8}$',text[max(0,m.start()-18):m.start()],re.I):
            issues.append('UNSUPPORTED_CONFIDENCE_CLAIM');break
    if evidence.get('shadow_training_replay'):
        for clause in re.split(r'[.;!?\u3002\uff1b\uff01\uff1f]|\b(?:but|however)\b|\u4f46\u662f|\u7136\u800c',text,flags=re.I):
            pos=0
            for m in re.finditer(r'independent(?:ly)?\s+(?:test|validation|validated)|\u72ec\u7acb(?:\u5916\u90e8)?(?:\u6d4b\u8bd5|\u9a8c\u8bc1|\u6cdb\u5316)',clause,re.I):
                before=clause[pos:m.start()];after=clause[m.end():];pos=m.end()
                if re.search(r'(?:\b(?:not|no|without|never|lacks?)\b\s*(?:\w+\s+){0,2}|(?:\u6ca1\u6709|\u672a\u7ecf|\u5c1a\u672a|\u5e76\u975e|\u4e0d\u662f|\u4e0d\u6784\u6210|\u65e0\u6cd5)(?:\u901a\u8fc7)?)$',before,re.I):continue
                if re.match(r'\s+(?:is|was|remains)\s+(?:not|unavailable|absent|required|needed|necessary)\b',after,re.I):continue
                if re.search(r'\b(?:only if|if|unless|when|would|could|may|might|will|requires?)\b|\u5982\u679c|\u82e5|\u9700\u8981|\u5c1a\u9700|\u5fc5\u987b|\u5c06\u6765',before,re.I):continue
                issues.append('TRAINING_REPLAY_NOT_INDEPENDENT');break
    stop=structured.get('stop_reason')
    checks={'NO_LABELS':('target_available',False),'NO_REVIEWED_PREDICTION':('successful_reviewed_predictions',0),
            'NO_FIT_AUTHORIZATION':('fits_authorized',False),'NO_TOOL_AVAILABLE':('can_test',False),
            'BUDGET_EXHAUSTED':('budget_exhausted',True),'VALID_INNER_MEASUREMENT':('valid_receipt_count',None),
            'RESEARCH_PREVIEW_COMPLETED':('cordoba_preview_accepted_count',2)}
    if decision.get('action')=='STOP':
        if stop not in checks:issues.append('STOP_REASON_UNSUPPORTED')
        else:
            k,expected=checks[stop]
            if k not in checked or (expected is None and not (type(checked.get(k)) is int and checked[k]>0)) or (expected is not None and checked.get(k)!=expected):issues.append('STOP_REASON_NOT_GROUNDED:'+k)
    elif stop is not None:issues.append('NON_STOP_REASON_MUST_BE_NULL')
    return {'accepted':not issues,'issues':sorted(set(issues)),'checked_claims':checked,
            'data_limit':'NO_LABELS' if evidence.get('target_available') is False else 'DATA_AVAILABLE_OR_OTHER_LIMIT',
            'model_limit':'NO_REVIEWED_PREDICTION' if evidence.get('successful_reviewed_predictions')==0 else 'REVIEWED_PREDICTION_AVAILABLE' if evidence.get('successful_reviewed_predictions') else 'UNKNOWN_NOT_TESTED',
            'scope':'RULE_CHECK_ONLY_NOT_FULL_SEMANTIC_VERIFICATION'}

def metrics(rows):
    if len(rows)<2:raise ValueError('INSUFFICIENT_OOF_ROWS')
    y=[float(r['y_true']) for r in rows];p=[float(r['y_pred']) for r in rows]
    if not all(math.isfinite(v) for v in y+p):raise ValueError('NONFINITE_OOF_VALUES')
    delta=[a-b for a,b in zip(p,y)];sst=sum((x-statistics.mean(y))**2 for x in y)
    return {'n':len(y),'RMSE':math.sqrt(sum(v*v for v in delta)/len(y)),
            'MAE':sum(abs(v) for v in delta)/len(y),
            'R2':1-sum(v*v for v in delta)/sst if sst>0 else None,
            'BIAS':statistics.mean(delta)}

def validate_receipt(receipt, rows, expected, fold_map, truth_by_id, group_by_id):
    if receipt['status']!='VALID':return {'receipt_id':receipt['receipt_id'],'status':'FAILED_NO_SCORE','issues':['FAILED_CANDIDATE']}
    seen=[r['sample_id'] for r in rows]
    if len(seen)!=len(expected) or len(set(seen))!=len(seen) or set(seen)!=set(expected):raise ValueError('OOF_SAMPLE_IDENTITY')
    for r in rows:
        sid=r['sample_id']
        if sid not in truth_by_id or not math.isclose(float(r['y_true']),float(truth_by_id[sid]),abs_tol=1e-10,rel_tol=0):raise ValueError('OOF_TRAIN_TRUTH_MISMATCH')
        if r['physical_id']!=group_by_id[sid] or r['inner_fold']!=fold_map[sid]:raise ValueError('OOF_GROUP_OR_FOLD_MISMATCH')
    actual=metrics(rows)
    for key,value in actual.items():
        recorded=receipt['inner_metrics'].get(key)
        if value is None:
            if recorded is not None:raise ValueError('OOF_METRIC_MISMATCH:'+key)
        elif recorded is None or not math.isclose(float(recorded),value,rel_tol=1e-8,abs_tol=1e-10):raise ValueError('OOF_METRIC_MISMATCH:'+key)
    issues=[]
    if all(float(v)>=0 for v in truth_by_id.values()) and any(float(r['y_pred'])<0 for r in rows):issues.append('NEGATIVE_INNER_PREDICTIONS')
    return {'receipt_id':receipt['receipt_id'],'status':'VALIDATED_INNER_ONLY','target':receipt['target'],
            'candidate_id':receipt['candidate_id'],'metrics':actual,'issues':issues,
            'validation_limit':'NOT_INDEPENDENT_EXTERNAL_VALIDATION'}

def recommendation(checks, pairs, remaining_candidates):
    issues=[i for c in checks for i in c.get('issues',[])]
    for p in pairs:
        gains=p.get('effect',{}).get('paired_masking_losses',[])
        if gains and any(v>0 for v in gains) and any(v<0 for v in gains):issues.append('PAIRED_FOLD_DIRECTION_CONFLICT')
    valid=any(c.get('status')=='VALIDATED_INNER_ONLY' for c in checks)
    return {'action':'RETRY_OPTION' if issues and remaining_candidates>0 else 'ACCEPT_EXPLORATORY' if valid and not issues else 'ABSTAIN',
            'issues':sorted(set(issues)),'model_validation':'INNER_ONLY' if valid else 'UNKNOWN',
            'quantitative_deployment':'REQUIRES_REVIEWED_MODEL_AND_INDEPENDENT_EVIDENCE',
            'independent_test':'NOT_EVALUATED','chemistry':'HYPOTHESES_NOT_IDENTIFICATION'}

def check_inference(value, target, dataset_id):
    if value.get('target')!=target or value.get('input_dataset_id')!=dataset_id:raise ValueError('PREDICTION_BINDING_MISMATCH')
    if value.get('validation_scope') not in ('INDEPENDENT_OUTER','INDEPENDENT_EXTERNAL_TEST'):
        raise ValueError('PREDICTION_LACKS_APPROVED_VALIDATION')
    if value.get('applicability',{}).get('status')!='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS':raise ValueError('PREDICTION_OUTSIDE_APPLICABILITY')
    if not value.get('model_sha256') or value.get('metrics')!='NOT_AVAILABLE_FOR_UNLABELLED_SAMPLE':raise ValueError('PREDICTION_EVIDENCE_INCOMPLETE')
    predictions=value.get('predictions')
    if not isinstance(predictions,list) or not predictions:raise ValueError('PREDICTION_EMPTY')
    if any(not math.isfinite(float(p['y_pred'])) or float(p['y_pred'])<0 for p in predictions):raise ValueError('PREDICTION_NONFINITE_OR_NEGATIVE')
    return 'VALIDATED_ADAPTER_OUTPUT_NOT_NEW_SAMPLE_ACCURACY'

def check_shadow(value, independent_ood=None):
    """Check recorded screen arithmetic and replay labeling, independent of LLM text."""
    ood=value.get('ood',{});status=ood.get('status');allowed=value.get('modeler_allowed')
    if status in ('NOT_RUN','CHECK_ERROR'):
        if value.get('status')!='ABSTAIN' or allowed is not False or value.get('model_predict_called') is not False or 'raw_prediction' in value:raise ValueError('SHADOW_CHECK_ERROR_NOT_BLOCKED')
        return {'status':'ABSTAIN','ood_status':status,'modeler_allowed':False}
    checks=ood.get('checks')
    if not isinstance(checks,list) or len(checks)!=2 or {x.get('space') for x in checks}!={'raw','snv'}:raise ValueError('SHADOW_OOD_RECEIPT_INVALID')
    for c in checks:
        threshold=float(c['threshold']);near=c['nearest']
        if len(near)!=1 or not math.isfinite(threshold) or threshold<=0 or not math.isfinite(float(near[0])) or float(near[0])<0:raise ValueError('SHADOW_OOD_DISTANCE_INVALID')
        if type(c.get('in_range')) is not bool or c['in_range']!=(float(near[0])<=threshold):raise ValueError('SHADOW_OOD_ARITHMETIC_CONFLICT')
    passed=all(c['in_range'] for c in checks)
    if status!=('DEVELOPMENT_DISTRIBUTION_SCREEN_PASS' if passed else 'STATISTICAL_OUT_OF_DOMAIN'):raise ValueError('SHADOW_OOD_STATUS_CONFLICT')
    cross_check='NOT_AVAILABLE'
    if independent_ood and independent_ood.get('status') in ('DEVELOPMENT_DISTRIBUTION_SCREEN_PASS','STATISTICAL_OUT_OF_DOMAIN'):
        if independent_ood['status']!=status:raise ValueError('SHADOW_OOD_INDEPENDENT_CONFLICT')
        other={c['space']:c for c in independent_ood['checks']}
        for c in checks:
            ref=other[c['space']]
            if c['in_range']!=ref['in_range'] or not math.isclose(float(c['threshold']),float(ref['threshold']),rel_tol=1e-12,abs_tol=1e-15) or len(ref['nearest'])!=1 or not math.isclose(float(c['nearest'][0]),float(ref['nearest'][0]),rel_tol=1e-12,abs_tol=1e-15):raise ValueError('SHADOW_OOD_INDEPENDENT_CONFLICT')
        cross_check='MATCHED_INDEPENDENT_INPUT_SCREEN'
    if not passed and (value.get('status')!='ABSTAIN' or allowed is not False or 'raw_prediction' in value):raise ValueError('SHADOW_OOD_NOT_BLOCKED')
    identity=value.get('sample_identity',{}).get('status','OVERLAP_UNKNOWN')
    if identity not in ('TRAINING_SAMPLE_CONFIRMED','EXACT_SPECTRAL_DUPLICATE_CONFIRMED','NO_EXACT_MATCH_DETECTED','OVERLAP_UNKNOWN'):raise ValueError('SHADOW_IDENTITY_STATUS_INVALID')
    replay=identity in ('TRAINING_SAMPLE_CONFIRMED','EXACT_SPECTRAL_DUPLICATE_CONFIRMED')
    if allowed and replay and value.get('status') not in ('TRAINING_REPLAY_ONLY','ABSTAIN'):raise ValueError('TRAINING_REPLAY_MISLABELED')
    if value.get('status')=='TRAINING_REPLAY_ONLY' and not replay:raise ValueError('TRAINING_REPLAY_WITHOUT_MATCH')
    if value.get('status') not in ('ABSTAIN','TRAINING_REPLAY_ONLY','DEVELOPMENT_ONLY_SHADOW'):raise ValueError('SHADOW_STATUS_INVALID')
    if value.get('status')=='ABSTAIN' and 'raw_prediction' in value:raise ValueError('SHADOW_ABSTAIN_EXPOSES_VALUE')
    if allowed and not passed:raise ValueError('SHADOW_MODEL_CALLED_OUTSIDE_DOMAIN')
    if value.get('model_predict_called') and not allowed:raise ValueError('SHADOW_UNAUTHORIZED_MODEL_CALL')
    if value.get('status')!='ABSTAIN' and (not allowed or value.get('model_predict_called') is not True or not isinstance(value.get('raw_prediction'),(float,int)) or not math.isfinite(value['raw_prediction'])):raise ValueError('SHADOW_OUTPUT_WITHOUT_CALL')
    if value.get('status')!='ABSTAIN':
        output=value.get('output_screen',{})
        if output.get('status')!='OUTPUT_RANGE_UNVERIFIED' or output.get('range_check')!='NOT_PERFORMED' or output.get('no_reference_labels_read') is not True or value.get('clinical_or_deployment_use')!='PROHIBITED':raise ValueError('SHADOW_OUTPUT_RANGE_STATUS_INVALID')
    return {'status':'CHECKED','ood_status':status,'sample_identity_status':identity,
            'training_replay_only':replay,'modeler_allowed':bool(allowed),'independent_validation':'NOT_ESTABLISHED','cross_check':cross_check,
            'ood_limit':'HEURISTIC_SCREEN_NOT_CONFIDENCE_OR_GENERALIZATION_GUARANTEE'}

def model_conflicts(receipts):
    issues=[]
    candidates=[r for r in receipts if r.get('status')=='VALID' and r.get('ablation') is None]
    for i,a in enumerate(candidates):
        for b in candidates[i+1:]:
            if a['target']!=b['target'] or a['split_sha256']!=b['split_sha256']:continue
            x,y=a.get('fold_metrics',[]),b.get('fold_metrics',[])
            if len(x)!=len(y) or not x:raise ValueError('MODEL_FOLD_COMPARISON_MISMATCH')
            diffs=[float(v['RMSE'])-float(u['RMSE']) for u,v in zip(x,y)]
            if any(v>0 for v in diffs) and any(v<0 for v in diffs):issues.append('MODEL_COMPARISON_FOLD_DIRECTION_CONFLICT')
    return sorted(set(issues))
