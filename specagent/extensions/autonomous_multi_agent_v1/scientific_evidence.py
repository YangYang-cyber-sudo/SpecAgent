"""Read-only PLSR explanations in fitted feature space; no estimator fitting."""
import math
import numpy as np

def explain_plsr(model, X, axis, target, prediction, intervals):
    from webapp.auto_analysis import plsr_vip, plsr_coefficients
    axis=np.asarray(axis,float); X=np.asarray(X,float)
    if axis.shape!=(700,) or X.shape!=(1,700) or not np.array_equal(axis,np.arange(1100.,2500.,2.)) or not np.isfinite(X).all():
        raise ValueError('FEATURE_AXIS_OR_INPUT_INVALID')
    vip=plsr_vip(model,axis)
    coefficients=plsr_coefficients(model,axis)
    plsr=model.model
    z=np.asarray(model.x_scaler.transform(model.prep._prep(X)),float).reshape(-1)
    beta=np.asarray(plsr.coef_,float).reshape(-1)
    center=np.asarray(plsr._x_mean,float).reshape(-1)
    if z.shape!=(700,) or beta.shape!=(700,) or center.shape!=(700,):raise ValueError('PLSR_SHAPE_UNSUPPORTED')
    ys=float(model.y_scaler.scale_[0]); ym=float(model.y_scaler.mean_[0])
    base=ym+ys*float(np.asarray(plsr.intercept_).reshape(-1)[0])
    local=(z-center)*beta*ys
    reconstructed=float(base+local.sum())
    if not math.isclose(reconstructed,float(prediction),rel_tol=1e-8,abs_tol=1e-8):raise ValueError('LOCAL_ADDITIVITY_MISMATCH')
    rows=[]
    for lo,hi in intervals:
        mask=(axis>=float(lo))&(axis<=float(hi))
        if not mask.any():continue
        val=float(local[mask].sum())
        rows.append({'lo_nm':float(lo),'hi_nm':float(hi),'n_channels':int(mask.sum()),'mean_vip':float(vip[mask].mean()),'mean_abs_coefficient':float(np.abs(coefficients[mask]).mean()),'local_contribution':val,'direction':'POSITIVE' if val>0 else 'NEGATIVE' if val<0 else 'ZERO'})
    return {'status':'SUPPORTED','target':target,'axis_nm':axis.tolist(),'vip':vip.tolist(),'coefficient_standardized_x_and_y':beta.tolist(),'coefficient_preprocessed_y_units':coefficients.tolist(),
      'local_contributions':local.tolist(),'baseline':base,'reconstructed_prediction':reconstructed,'intervals':rows,
      'reference':'FITTED_PLS_INTERNAL_CENTER_AFTER_MODEL_EMBEDDED_PREPROCESSING_AND_X_SCALER',
      'unit':'UNKNOWN','dry_wet_basis':'UNKNOWN','model_level':'DEVELOPMENT_ONLY_SHADOW',
      'permutation':'UNSUPPORTED_WITHOUT_APPROVED_VALIDATION_FEATURES_AND_LABELS',
      'limitation':'Additive in preprocessed features, not independent raw wavelengths; SNV couples channels. Association is not chemical causality.'}

def check_contribution(obj, prediction, target):
    if obj.get('status')!='SUPPORTED' or obj.get('target')!=target:raise ValueError('CONTRIBUTION_IDENTITY')
    v=np.asarray(obj.get('local_contributions'),float);axis=np.asarray(obj.get('axis_nm'),float)
    if v.shape!=(700,) or not np.isfinite(v).all() or not np.array_equal(axis,np.arange(1100.,2500.,2.)):raise ValueError('CONTRIBUTION_AXIS')
    if not math.isclose(float(obj['baseline'])+float(v.sum()),float(prediction),rel_tol=1e-8,abs_tol=1e-8):raise ValueError('CONTRIBUTION_SUM_MISMATCH')
    vip=np.asarray(obj.get('vip',[]),float);coeff=np.asarray(obj.get('coefficient_preprocessed_y_units',[]),float);standard=np.asarray(obj.get('coefficient_standardized_x_and_y',[]),float)
    if vip.shape!=(700,) or coeff.shape!=(700,) or standard.shape!=(700,) or not np.isfinite(vip).all() or not np.isfinite(coeff).all() or not np.isfinite(standard).all() or (vip<0).any():raise ValueError('CONTRIBUTION_GLOBAL_SHAPE')
    for r in obj.get('intervals',[]):
        mask=(axis>=r['lo_nm'])&(axis<=r['hi_nm'])
        if not mask.any() or not math.isclose(float(v[mask].sum()),float(r['local_contribution']),abs_tol=1e-8):raise ValueError('CONTRIBUTION_INTERVAL_MISMATCH')
    return {'status':'CHECKED','scope':'NUMERIC_CONSISTENCY_NOT_CHEMICAL_VALIDATION'}


def chemical_candidates(contribution, historical):
    """Pair current model intervals with only constituent-matching sourced hypotheses."""
    target=contribution.get('target'); aliases={'oil':('oil','fatty','fat'),'protein':('protein',),'starch':('starch',),'moisture':('moisture','water')}
    if contribution.get('status')!='SUPPORTED' or target not in aliases:raise ValueError('VALID_TARGET_CONTRIBUTION_REQUIRED')
    index={(float(b['lo_nm']),float(b['hi_nm'])):b for b in historical['bands']};out=[]
    for region in contribution['intervals']:
        source=index.get((region['lo_nm'],region['hi_nm']),{});matches=[]
        for c in source.get('literature',[]):
            text=str(c.get('constituent','')).lower()
            if not any(word in text for word in aliases[target]):continue
            level=c.get('level','UNKNOWN'); reference=c.get('reference')
            if not isinstance(reference,dict) or not reference:continue
            if level=='CORN_LITERATURE_ASSOCIATION':strength='CANDIDATE_SUPPORT';matrix='CORN'
            elif level=='CORN_PREDICTIVE_ENVELOPE':strength='WEAK_SUPPORT';matrix='CORN'
            elif level=='TRANSFERRED_OTHER_MATRIX':strength='WEAK_SUPPORT';matrix='OTHER_MATERIAL'
            else:continue
            matches.append({'classification':strength,'constituent':c.get('constituent','UNKNOWN'),'vibration':c.get('vibration','UNKNOWN'),
                'bond':c.get('bond','UNKNOWN'),'material_matrix':matrix,'reference':reference,'source_id':c.get('source'),
                'caveat':c.get('caveat','UNKNOWN')})
        out.append({'lo_nm':region['lo_nm'],'hi_nm':region['hi_nm'],'target':target,
            'local_model_contribution':region['local_contribution'],'mean_vip':region['mean_vip'],
            'classification':'CANDIDATE_SUPPORT' if any(x['classification']=='CANDIDATE_SUPPORT' for x in matches) else 'WEAK_SUPPORT' if matches else 'UNKNOWN',
            'literature':matches,'interpretation_limit':'Literature association and fitted-model contribution do not prove molecular identity or causality.'})
    return out


def check_chemistry(contribution, historical):
    if contribution.get('chemical_candidates')!=chemical_candidates(contribution,historical):raise ValueError('CHEMISTRY_SOURCE_OR_TARGET_MISMATCH')
    return {'status':'CHECKED','scope':'SOURCE_MAPPING_ONLY_NOT_CHEMICAL_PROOF'}
