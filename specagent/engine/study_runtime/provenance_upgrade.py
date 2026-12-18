"""One explicit zero-fit V2.1 source/provenance transition, never restamp history."""
import time
from pathlib import Path
from .common import ROOT,Blocked,read,write,clone,digest,sha,safe,within
from .checkpoint import command_lock,inspect,inspect_reviewed_v21_for_upgrade,source_identity,_commit_snapshot
from .runtime_contract import validate_contract,make_route,validate_route
from .legacy_v21_identity import LEGACY_SOURCE,LEGACY_RELEASE_ZIP_SHA

RECEIPT='PROVENANCE_SOURCE_UPGRADE.json'


def config_body(c):return {k:v for k,v in c.items() if k not in ('config_sha','provenance_upgrade')}


def verify_continuation(c):
    """All old scientific/environment bindings remain equal; only source/route differ."""
    root=safe(c['output']);ref=c.get('provenance_upgrade')
    if type(ref) is not dict or set(ref)!={'path','sha256'} or safe(ref['path'])!=root/RECEIPT or sha(root/RECEIPT)!=ref['sha256']:
        raise Blocked('PROVENANCE_UPGRADE_RECEIPT_BINDING')
    r=read(root/RECEIPT);old=read(root/'RUN_CONFIG.json')
    if r['schema']!='V21_EXPLICIT_PROVENANCE_SOURCE_UPGRADE' or sha(root/'RUN_CONFIG.json')!=r['original_config_file_sha256'] or old['config_sha']!=r['original_config_sha']:
        raise Blocked('ORIGINAL_RUN_CONFIG_CHANGED')
    expected=config_body(old);expected.update(source_identity=source_identity(),decision_route=r['decision_route'])
    validate_route(r['decision_route'],old['contract']['model'])
    if config_body(c)!=expected or digest(config_body(c))!=r['continuation_config_body_sha'] or r['old_source_identity']!=LEGACY_SOURCE or r['new_source_identity']!=source_identity():
        raise Blocked('CONTINUATION_SCIENCE_OR_SOURCE_DRIFT')
    return r


def active_run_config(root):
    """New prediction seals bind the continuation config, not the historical one."""
    root=safe(root)
    if not (root/RECEIPT).exists():return read(root/'RUN_CONFIG.json')
    receipt=read(root/RECEIPT);path=safe(receipt['continuation_config_path'])
    if not within(path,ROOT):raise Blocked('CONTINUATION_CONFIG_PATH_ESCAPE')
    c=read(path)
    if c.get('config_sha')!=digest({k:v for k,v in c.items() if k!='config_sha'}):raise Blocked('CONTINUATION_CONFIG_SHA')
    verify_continuation(c);return c


def _legacy_config(c,root,legacy_release):
    from .runner import environment_identity
    expected_keys={'schema','contract','train_binding','source_identity','reuse_manifest_sha','environment','shared_prefix','output','config_sha'}
    if set(c)!=expected_keys or c['schema']!='CONTROLLED_RUN_CONFIG_V2' or c['config_sha']!=digest(config_body(c)):
        raise Blocked('LEGACY_CONFIG_SCHEMA_OR_SHA')
    if safe(c['output'])!=root or read(root/'RUN_CONFIG.json')!=c or c['source_identity']!=LEGACY_SOURCE:
        raise Blocked('LEGACY_CONFIG_OR_SOURCE_IDENTITY')
    observed={p.relative_to(legacy_release).as_posix():sha(p) for p in sorted((legacy_release/'study_runtime').glob('*.py'))}
    if observed!=LEGACY_SOURCE:raise Blocked('REVIEWED_LEGACY_SOURCE_FILES_CHANGED')
    if c['reuse_manifest_sha']!=sha(legacy_release/'REUSE_MANIFEST.json') or c['reuse_manifest_sha']!=sha(ROOT/'REUSE_MANIFEST.json'):
        raise Blocked('FROZEN_DEPENDENCY_BINDING_CHANGED')
    from .frozen import verify_frozen
    verify_frozen();validate_contract(c['contract'])
    if c['environment']!=environment_identity(c['contract']['method']):raise Blocked('APPROVED_INTERPRETER_OR_ENVIRONMENT_CHANGED')
    if digest(c['train_binding'])!=c['contract']['train_binding_sha'] or c['shared_prefix'] is not None:raise Blocked('LEGACY_DATA_BINDING')


def upgrade(config_path,legacy_release,new_config,expected_request,expected_candidates,expected_inner_fits,
            decision_environment='SERVER_DSH_SELF'):
    started=time.monotonic();config_path=safe(config_path);legacy_release=safe(legacy_release);new_config=safe(new_config)
    c=read(config_path);root=safe(c['output'])
    if config_path!=root/'RUN_CONFIG.json' or not within(root,legacy_release/'runs') or legacy_release==ROOT:
        raise Blocked('ORIGINAL_RELEASE_AND_RUN_PATH_REQUIRED')
    if not within(new_config,ROOT) or new_config.relative_to(ROOT).parts[0] not in ('configs','runs') or not new_config.parent.is_dir():
        raise Blocked('NEW_CONFIG_MUST_BE_IN_PATCH_RELEASE')
    if decision_environment!='SERVER_DSH_SELF':raise Blocked('THIS_UPGRADE_ONLY_LOCAL_PENDING_TO_SERVER_SELF')
    with command_lock(root):
        if (root/RECEIPT).exists():
            inspect(root)  # Orphan STARTED operations still STOP, never auto-repair.
            existing=read(new_config)
            if existing.get('config_sha')!=digest({k:v for k,v in existing.items() if k!='config_sha'}):raise Blocked('CONTINUATION_CONFIG_SHA')
            r=verify_continuation(existing)
            if r['old_pending_request_id']!=expected_request:raise Blocked('UPGRADE_IDEMPOTENCY_REQUEST_MISMATCH')
            return dict(status='ALREADY_UPGRADED_NO_WRITES',new_config=str(new_config),new_request_id=r['new_pending_request_id'],fits_added=0,submissions_added=0)
        _legacy_config(c,root,legacy_release)
        if new_config.exists():raise Blocked('CONTINUATION_CONFIG_MUST_BE_NEW')
        before=inspect_reviewed_v21_for_upgrade(root)
        from .frozen import verify_frozen
        expected_binding=dict(contract=c['contract'],training=c['train_binding']['identity'],seed=c['contract']['seed'],
            dependencies={r:item['sha256'] for r,item in verify_frozen().items()})
        if before['binding']!=expected_binding or digest(before['binding'])!=before['state_id'] or \
                read(root/'STATE_BINDING.json')!=dict(expected_binding,state_id=before['state_id']):
            raise Blocked('LEGACY_SESSION_BINDING_DRIFT')
        if before['status']!='ACTIVE' or len(before['records'])!=expected_candidates or sum(f['phase']=='INNER' for f in before['fits'])!=expected_inner_fits or \
                any(f['status']=='STARTED' for f in before['fits']) or expected_candidates>24 or expected_inner_fits>72:
            raise Blocked('EXPECTED_ACTIVE_COUNTS_OR_UNKNOWN_INTERRUPTION')
        pending=[(k,e) for k,e in before['requests'].items() if not e['applied'] and not e.get('superseded_by')]
        if len(pending)!=1 or pending[0][0]!=expected_request:raise Blocked('EXACT_SINGLE_PENDING_REQUEST_REQUIRED')
        _,entry=pending[0];old=entry['request'];folder=root/'requests'/expected_request
        if entry['attempts'] or before['applied'].get(expected_request) or set(p.name for p in folder.iterdir())!={'REQUEST.json','DECISION_FORMAT.json'}:
            raise Blocked('PENDING_REQUEST_ALREADY_ATTEMPTED_OR_UNKNOWN_FILES')
        if read(folder/'REQUEST.json')!=old or old['source_identity']!=LEGACY_SOURCE or old['state_id']!=before['state_id'] or \
                old['strategy_state_sha']!=digest(before['cursor']) or old['payload']['budget']['evaluated']!=expected_candidates or old['decision_environment']!='LOCAL_DSH_HARNESS':
            raise Blocked('PENDING_REQUEST_STATE_OR_ORIGIN_DRIFT')
        for i,r in enumerate(before['records']):
            if read(root/('candidate_%03d'%i)/'receipt.json')!=r or r['candidate_id']!=r['candidate']['candidate_id']:
                raise Blocked('LEGACY_CANDIDATE_RECEIPT_CHANGED')
        if sum(r['fit_episodes'] for r in before['records'])!=expected_inner_fits:raise Blocked('LEGACY_FIT_ARITHMETIC')
        route=make_route(c['contract']['model'],decision_environment)
        after=clone(before);after['revision']+=1;after['source_identity']=source_identity();after['cursor']['decision_route']=route
        from .controlled_bridge import superseding_request
        new=superseding_request(old,route,after['cursor'],after['revision'])
        if new['request_id']==expected_request or new['input_sha']!=old['input_sha'] or new['payload']!=old['payload']:
            raise Blocked('REISSUE_IDENTITY_OR_SCIENTIFIC_INPUT_CHANGE')
        after['requests'][expected_request].update(superseded_by=new['request_id'],superseded_reason='DECISION_ORIGIN_UPGRADE',status='SUPERSEDED')
        after['requests'][new['request_id']]=dict(request=new,attempts=[],applied=False,logical_request_id=new['logical_request_id'])
        for key in ('records','fits','guard','registry','usage','applied','model_invocations','transform_counts','gp_cost','binding','state_id'):
            if after[key]!=before[key]:raise Blocked('FORBIDDEN_TRAINING_OR_BUDGET_MUTATION:'+key)
        next_c=clone(c);next_c.update(source_identity=source_identity(),decision_route=route);next_c.pop('config_sha')
        receipt=dict(schema='V21_EXPLICIT_PROVENANCE_SOURCE_UPGRADE',original_config_sha=c['config_sha'],
            original_config_file_sha256=sha(root/'RUN_CONFIG.json'),old_source_identity=LEGACY_SOURCE,new_source_identity=source_identity(),
            reviewed_legacy_zip_sha=LEGACY_RELEASE_ZIP_SHA,state_id_preserved=before['state_id'],
            old_checkpoint_sha=before['checkpoint_sha256'],old_revision=before['revision'],new_revision=after['revision'],
            old_pending_request_id=expected_request,new_pending_request_id=new['request_id'],
            old_request_file_sha256=sha(folder/'REQUEST.json'),old_request_semantic_sha256=old['request_sha256'],
            new_request_semantic_sha256=new['request_sha256'],scientific_input_sha_preserved=old['input_sha'],
            decision_route=route,continuation_config_path=str(new_config),continuation_config_body_sha=digest(next_c),
            preserved_counts=dict(candidates=expected_candidates,inner_fits=expected_inner_fits,observed_submissions=len(before['usage']),
                logical_request_slots=sum(not e.get('superseded_by') for e in before['requests'].values())),
            preserved_state_sha=digest({k:before[k] for k in ('records','fits','guard','registry','usage','applied','model_invocations','binding')}),
            fits_added=0,llm_calls_made_by_upgrader=0,submissions_added=0,training_packets_read=False,wall_seconds=time.monotonic()-started)
        op='%06d_provenance_source_upgrade'%after['revision']
        write(root/'operations'/(op+'_STARTED.json'),dict(operation_id=op,before_revision=before['revision'],purpose='SOURCE_AND_ORIGIN_ONLY_NO_FIT'))
        dest=root/'requests'/new['request_id'];dest.mkdir()
        write(dest/'REQUEST.json',new)
        fmt=read(folder/'DECISION_FORMAT.json');fmt.update(request_sha256=new['request_sha256'],model=new['model'],decision_environment=decision_environment)
        write(dest/'DECISION_FORMAT.json',fmt);write(root/RECEIPT,receipt)
        next_c['provenance_upgrade']=dict(path=str(root/RECEIPT),sha256=sha(root/RECEIPT));next_c['config_sha']=digest(next_c)
        write(new_config,next_c)
        committed=_commit_snapshot(root,after,op)
        write(root/'operations'/(op+'_COMPLETED.json'),dict(operation_id=op,checkpoint_sha=committed['checkpoint_sha256']))
        return dict(status='PROVENANCE_UPGRADED_NO_EXECUTION',state_id=before['state_id'],new_config=str(new_config),
            new_request_id=new['request_id'],new_request_sha256=new['request_sha256'],
            request_file=str(dest/'REQUEST.json'),counts=receipt['preserved_counts'],fits_added=0,submissions_added=0)


def main():
    import argparse,json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--legacy-release',required=True)
    p.add_argument('--new-config',required=True);p.add_argument('--expected-request',required=True)
    p.add_argument('--expect-candidates',type=int,required=True);p.add_argument('--expect-inner-fits',type=int,required=True)
    a=p.parse_args();print(json.dumps(upgrade(a.config,a.legacy_release,a.new_config,a.expected_request,a.expect_candidates,a.expect_inner_fits),ensure_ascii=True,indent=2))


if __name__=='__main__':main()
