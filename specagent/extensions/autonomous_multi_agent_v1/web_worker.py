"""Run a user-created, single-use multi-agent task with the native transport."""
import argparse,sys
from webapp.common import ROOT,STORE,key,read,write,event
from webapp.native import app_config
from .workflow import run_new

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--config',required=True);a=p.parse_args()
    run=STORE/'runs'/key(a.run_id);info=read(run/'RUN.json');m=info.get('multi_agent',{})
    try:
        if m.get('real_llm_authorized') is not True or m.get('allow_fits') is not False or m.get('mode')!='FULL_SPECAGENT' or type(m.get('sealed_p01_replay')) is not bool:raise ValueError('MULTI_AGENT_BINDING_INVALID')
        cfg=app_config(a.config)
        replay=ROOT/'task_input/references/SPECAGENT_CORN_CONTRIB4_REPLAY_RESULT.zip' if m['sealed_p01_replay'] else None
        preview=m.get('research_preview',False)
        candidate=m.get('m5_candidate',False)
        if type(preview) is not bool or type(candidate) is not bool or (preview and replay) or (candidate and not preview):raise ValueError('PREVIEW_BINDING_INVALID')
        archives={'targets':str(ROOT/'task_input/references/SPECAGENT_CORN_FOUR_TARGET_V2_ACCEPTANCE.zip'),'protein':str(ROOT/'task_input/references/SPECAGENT_MODEL_ASSET_HANDOFF.zip')} if preview else None
        run_new(info['dataset_id'],info['goal'],'FULL_SPECAGENT',cfg,False,info['seed'],development_only_confirmed=True,replay_archive=replay,existing_run=a.run_id,shadow_archives=archives,research_preview=preview,m5_candidate=candidate)
        return 0
    except Exception as exc:
        write(run/'STATUS.json',{'state':'BLOCKED','error_class':type(exc).__name__,'reason':str(exc)[:250],'no_auto_retry':True})
        event(run,'ERROR','Multi-agent worker stopped; do not automatically retry.',error_class=type(exc).__name__)
        return 2
if __name__=='__main__':sys.exit(main())
