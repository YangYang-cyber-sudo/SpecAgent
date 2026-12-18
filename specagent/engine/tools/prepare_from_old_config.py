"""New experiment config from existing frozen data bindings, NOT Session migration."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from study_runtime.common import Blocked,read,write,sha,digest,safe,within
from study_runtime.runner import prepare
from study_runtime.runtime_contract import LIVE_METHODS,DECISION_ENVIRONMENTS


def prepare_new(old_config,old_sha,output,config,method=None,environment=None):
    old_config=safe(old_config);out=safe(output);config=safe(config)
    if sha(old_config)!=old_sha:raise Blocked('OLD_CONFIG_FILE_SHA')
    old=read(old_config)
    if old.get('schema')!='CONTROLLED_RUN_CONFIG_V2' or digest({k:v for k,v in old.items() if k!='config_sha'})!=old.get('config_sha') or \
            digest(old['train_binding'])!=old['contract']['train_binding_sha']:raise Blocked('OLD_CONFIG_BINDING_SHA')
    if not within(out,ROOT/'runs') or out.exists() or not out.parent.is_dir() or \
            not (within(config,ROOT/'configs') or within(config,ROOT/'runs')) or config.suffix!='.json' or config.exists():
        raise Blocked('NEW_EXPERIMENT_PATHS_REQUIRED')
    source=old['train_binding']['source'];task_path=config.with_name(config.stem+'.task.json')
    if task_path.exists():raise Blocked('NEW_TASK_ALREADY_EXISTS')
    write(task_path,source)
    c=prepare(task_path,method or old['contract']['method'],old['contract']['seed'],out,
        initialization_mode=old['contract']['initialization_mode'],
        decision_environment=environment or old['contract'].get('decision_environment','LOCAL_DSH_HARNESS'))
    if c['train_binding']['identity']!=old['train_binding']['identity'] or c['train_binding']['cell']!=old['train_binding']['cell']:
        raise Blocked('OLD_TO_NEW_DATA_OR_SPLIT_DRIFT')
    write(config,c)
    return dict(config=str(config),config_sha=c['config_sha'],dataset=c['contract']['dataset_id'],method=c['contract']['method'],
        model_catalogue=c['contract']['models'],source_data_and_split_unchanged=True,old_session_not_migrated=True,estimator_fits=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--old-config',required=True);p.add_argument('--old-sha',required=True)
    p.add_argument('--output',required=True);p.add_argument('--config',required=True);p.add_argument('--method',choices=LIVE_METHODS)
    p.add_argument('--decision-environment',choices=DECISION_ENVIRONMENTS)
    a=p.parse_args();value=prepare_new(a.old_config,a.old_sha,a.output,a.config,a.method,a.decision_environment)
    print(json.dumps(value,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
