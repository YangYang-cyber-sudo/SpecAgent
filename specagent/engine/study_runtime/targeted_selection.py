"""Training-side conditional recipe insurance; descriptive, never a significance test."""
import math
import numpy as np
from .common import Blocked
POLICY='CONDITIONAL_RECIPE_RISK_V281'

def group_risk(row):
    groups=row.get('groups',row.get('recipe_evidence'))
    if not groups or len(groups)!=3:raise Blocked('RECIPE_RISK_NEEDS_THREE_VERIFIED_GROUPS')
    if len({g['recipe'] for g in groups})!=3:raise Blocked('DUPLICATE_RECIPE')
    if any(type(g['n']) is not int or g['n']<2 or not all(math.isfinite(g[k]) for k in ('RMSE','BIAS')) or g['RMSE']<0 or abs(g['BIAS'])>g['RMSE']+1e-7 for g in groups):raise Blocked('INVALID_RECIPE_MEASUREMENTS')
    errors=np.array([g['RMSE'] for g in groups]);bias=np.array([g['BIAS'] for g in groups]);scale=max(row['pooled_rmse'],1e-12)
    cv=float(np.std(errors)/max(np.mean(errors),1e-12));spread=float(np.ptp(errors)/scale)
    reliable=min(g['n'] for g in groups)>=20
    severe_error=cv>=.30 and spread>=.50
    severe_bias=float(np.max(abs(bias)))/scale>=.75 and float(np.ptp(bias))/scale>=.50
    return dict(severe=reliable and (severe_error or severe_bias),reliable_group_sizes=reliable,
        RMSE_cv=cv,relative_RMSE_range=spread,worst=float(max(errors)),max_abs_bias=float(max(abs(bias))),
        bias_range=float(np.ptp(bias)),group_sizes={g['recipe']:g['n'] for g in groups},
        interpretation='PREDECLARED_DESCRIPTIVE_RISK;NO_INDEPENDENT_REPLICATE_OR_SIGNIFICANCE_CLAIM')

def conditional_rank(rows,tolerance):
    if tolerance not in (.05,.10,.15):raise Blocked('UNREGISTERED_RECIPE_TOLERANCE')
    ordered=sorted(rows,key=lambda r:(r['pooled_rmse'],r['index']))
    if not ordered:return ordered,dict(activated=False,reason='NO_VALID_RECORDS')
    base=ordered[0];risk=group_risk(base);admitted=[]
    if risk['severe']:
        for r in ordered[1:]:
            if r['pooled_rmse']>base['pooled_rmse']*(1+tolerance):continue
            other=group_risk(r)
            # Require a meaningful risk reduction and constrain bias deterioration.
            # Sample counts participate in eligibility; a tiny noisy group cannot veto.
            worst_gain=(risk['worst']-other['worst'])/max(risk['worst'],1e-12)
            bias_gain=(risk['max_abs_bias']-other['max_abs_bias'])/max(base['pooled_rmse'],1e-12)
            improves=(worst_gain>=.05 and other['RMSE_cv']<risk['RMSE_cv']) or (bias_gain>=.10 and other['worst']<=risk['worst'])
            if improves and other['max_abs_bias']<=max(risk['max_abs_bias'],base['pooled_rmse']):admitted.append((r,other))
    admitted.sort(key=lambda pair:(pair[1]['worst'],pair[1]['max_abs_bias'],pair[0]['pooled_rmse'],pair[0]['index']))
    chosen=admitted[0][0] if admitted else base
    return [chosen]+[r for r in ordered if r['candidate_id']!=chosen['candidate_id']],dict(
        activated=chosen is not base,reason='MEASURED_SEVERE_GROUP_RISK_AND_SUPPORTED_TRADEOFF' if chosen is not base else 'POOLED_FIRST_NO_SUPPORTED_INSURANCE',
        pooled_champion=base['candidate_id'],selected=chosen['candidate_id'],baseline_risk=risk,tolerance=tolerance,
        selection_loss_RMSE=chosen['pooled_rmse']-base['pooled_rmse'])
