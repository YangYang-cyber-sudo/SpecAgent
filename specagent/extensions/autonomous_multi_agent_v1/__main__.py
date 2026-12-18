"""Start one new native Corn session. This command never resumes unknown work."""
import argparse
import json

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset-id',required=True,help='dataset_id returned by the existing Corn upload API')
    p.add_argument('--config',required=True,help='existing approved SpecAgent Web config')
    p.add_argument('--mode',required=True,choices=('CLASSICAL','PROMPT_ONLY','TOOL_ASSISTED','FULL_SPECAGENT'))
    p.add_argument('--goal',default='Analyse this corn spectrum using only supported evidence.')
    p.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    p.add_argument('--allow-supervised-fits',action='store_true')
    p.add_argument('--attest-development-only',action='store_true',help='confirm the uploaded data contain no holdout or final-test labels')
    p.add_argument('--confirm-new-live-run',action='store_true')
    p.add_argument('--sealed-p01-replay',action='store_true',help='reuse only the pinned P01 training replay evidence; no predictions or fits')
    p.add_argument('--development-shadow',action='store_true',help='UNREVIEWED development-only shadow outputs')
    p.add_argument('--target-model-archive',help='pinned Corn target model acceptance ZIP')
    p.add_argument('--protein-model-archive',help='pinned protein f0 handoff ZIP')
    a=p.parse_args()
    if not a.confirm_new_live_run:raise SystemExit('NEW_LIVE_RUN_CONFIRMATION_REQUIRED')
    if not a.attest_development_only:raise SystemExit('DEVELOPMENT_ONLY_ATTESTATION_REQUIRED')
    if a.development_shadow and not (a.target_model_archive and a.protein_model_archive):raise SystemExit('SHADOW_ARCHIVES_REQUIRED')
    if a.sealed_p01_replay and (a.development_shadow or a.allow_supervised_fits or a.mode!='FULL_SPECAGENT'):raise SystemExit('REPLAY_REQUIRES_UNLABELLED_NO_FIT_FULL_MODE')
    from webapp.common import ROOT
    from webapp.native import app_config
    from .workflow import run_new
    shadow={'targets':a.target_model_archive,'protein':a.protein_model_archive} if a.development_shadow else None
    result=run_new(a.dataset_id,a.goal,a.mode,app_config(a.config),a.allow_supervised_fits,a.seed,development_only_confirmed=True,shadow_archives=shadow,replay_archive=(ROOT/'task_input/references/SPECAGENT_CORN_CONTRIB4_REPLAY_RESULT.zip') if a.sealed_p01_replay else None)
    print(json.dumps({'run_id':result['run_id'],'state':result['state'],'stop_reason':result['stop_reason'],
                      'counts':result['counts'],'scope':result['scope']},ensure_ascii=False))

if __name__=='__main__':main()
