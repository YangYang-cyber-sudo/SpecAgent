"""Prepare frozen train-side panels, run bounded screening, summarize. No outer input."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import qmc
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from study_runtime.common import Blocked,read,write,sha,digest,safe,clone
from study_runtime.runner import prepare,verify_config,open_state,status
from study_runtime.runtime_contract import LIVE_METHODS
from study_runtime.v24_registry import availability,NO_PCA
from study_runtime.v24_policy import options


def panel(old_config,old_sha,tag,methods,models=None,options_path=None):
    path=safe(old_config)
    if sha(path)!=old_sha:raise Blocked('OLD_CONFIG_SHA')
    old=read(path)
    if old['schema']!='CONTROLLED_RUN_CONFIG_V2' or digest({k:v for k,v in old.items() if k!='config_sha'})!=old['config_sha'] or digest(old['train_binding'])!=old['contract']['train_binding_sha']:
        raise Blocked('OLD_DATA_BINDING')
    import re
    if not re.fullmatch('[A-Za-z0-9_-]{1,80}',tag) or len(set(methods))!=len(methods):raise Blocked('NEW_UNIQUE_PANEL_TAG')
    task=old['train_binding']['source'];opt=options(task['dataset_id'],read(safe(options_path)) if options_path else None)
    configs=[]
    taskpath=ROOT/'configs'/(tag+'.task.json')
    if taskpath.exists() or (ROOT/'configs'/(tag+'.panel.json')).exists():raise Blocked('EXCLUSIVE_NEW_PANEL_ONLY')
    for method in methods:
        if (ROOT/'configs'/(tag+'_'+method+'.json')).exists() or (ROOT/'runs'/(tag+'_'+method)).exists():raise Blocked('EXCLUSIVE_NEW_PANEL_ONLY')
    write(taskpath,task)
    for method in methods:
        cfgpath=ROOT/'configs'/(tag+'_'+method+'.json');out=ROOT/'runs'/(tag+'_'+method)
        if cfgpath.exists() or out.exists():raise Blocked('EXCLUSIVE_NEW_PANEL_ONLY')
        cfg=prepare(taskpath,method,old['contract']['seed'],out,decision_environment='SERVER_DSH_SELF',model_catalogue=models,v24_options=opt)
        if cfg['train_binding']['identity']!=old['train_binding']['identity'] or cfg['train_binding']['cell']!=old['train_binding']['cell']:raise Blocked('FROZEN_TRAIN_SPLIT_DRIFT')
        write(cfgpath,cfg);configs.append(str(cfgpath))
    manifest=dict(schema='V24_TRAIN_PANEL_V1',configs=configs,training_identity=old['train_binding']['identity'],
        old_config_sha256=old_sha,model_availability=availability(),real_fits=0,LLM_calls=0,
        scope='TRAIN_SIDE_DEVELOPMENT_NOT_NEW_EXTERNAL_VALIDATION',no_automatic_promotion=True)
    write(ROOT/'configs'/(tag+'.panel.json'),manifest);return manifest


def screen(config,max_new,per_model):
    c=verify_config(read(safe(config)))
    if c['contract']['method']!='BO_ONLY_V2' or per_model not in (1,2) or type(max_new) is not int or not 1<=max_new<=24:raise Blocked('SCREEN_ONLY_BO_CONFIG_BOUNDED')
    s=open_state(c,create=not safe(c['output']).exists());d=s.engine.domain
    points=qmc.Sobol(d=12,scramble=True,seed=c['contract']['seed']).random_base2(5)
    rows=[]
    for i,model in enumerate(d.catalogue):
        for j in range(per_model):rows.append(d.decode(points[i+12*j],model,'RAW' if j==0 else 'SNV','NONE'))
    if len(rows)>24 or len({r['candidate_id'] for r in rows})!=len(rows):raise Blocked('SCREEN_PLAN_NOT_WITHIN_K24')
    plan=dict(schema='V24_FIXED_TRAIN_SCREEN_V1',config_sha=c['config_sha'],candidate_ids=[v['candidate_id'] for v in rows],per_model=per_model)
    path=s.root/'SCREEN_PLAN.json'
    if path.exists():
        if read(path)!=plan:raise Blocked('SCREEN_PLAN_DRIFT')
    else:s.transact('bind_screen_plan',lambda:write(path,plan))
    if [r['candidate_id'] for r in s.engine.records]!=plan['candidate_ids'][:len(s.engine.records)]:raise Blocked('SCREEN_NOT_FIXED_PREFIX')
    before=len(s.engine.records)
    for candidate in rows[before:before+max_new]:s.evaluate(candidate,source='V24_FIXED_TRAIN_SCREEN')
    return dict(status(s),screen_complete=len(s.engine.records)==len(rows),screen_scope='PRELIMINARY_CANDIDATES_NOT_TUNED_WINNER_PROOF',
        remaining_candidates=24-len(s.engine.records),outer_reads=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('availability')
    q=sub.add_parser('prepare-panel');q.add_argument('--old-config',required=True);q.add_argument('--old-sha',required=True);q.add_argument('--tag',required=True)
    q.add_argument('--methods',nargs='+',choices=LIVE_METHODS,default=['BO_ONLY_V2','RULE_BO_V2','AGENT_BO_V2']);q.add_argument('--models',nargs='+');q.add_argument('--options')
    q=sub.add_parser('screen');q.add_argument('--config',required=True);q.add_argument('--max-new',type=int,default=1);q.add_argument('--per-model',type=int,default=1)
    q=sub.add_parser('summarize');q.add_argument('--panel',required=True);q.add_argument('--out',required=True)
    a=p.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        if a.command=='availability':result=availability()
        elif a.command=='prepare-panel':result=panel(a.old_config,a.old_sha,a.tag,a.methods,a.models,a.options)
        elif a.command=='screen':result=screen(a.config,a.max_new,a.per_model)
        else:
            from study_runtime.report import analyze
            m=read(safe(a.panel))
            if set(m)-{'schema','configs','training_identity','old_config_sha256','model_availability','real_fits','LLM_calls','scope','no_automatic_promotion'}:raise Blocked('TRAIN_PANEL_NO_OUTER_DATA')
            configs=[verify_config(read(safe(p))) for p in m['configs']]
            joint=[c for c in configs if c['contract']['method'] in ('BO_ONLY_V2','RULE_BO_V2','AGENT_BO_V2')]
            if joint and any(c['contract']['models']!=joint[0]['contract']['models'] or c['contract']['v24_options']!=joint[0]['contract']['v24_options'] for c in joint):raise Blocked('UNMATCHED_NEW_MAIN_ARMS')
            result=analyze(configs,safe(a.out))
    print(json.dumps(result,ensure_ascii=True,allow_nan=False,indent=2))


if __name__=='__main__':main()
