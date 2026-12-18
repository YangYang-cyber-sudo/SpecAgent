"""One measured prefix, provenance-preserving reuse; never double-bill shared fits."""
from pathlib import Path
import shutil
from .common import Blocked,read,write,sha,digest,clone,safe,event
from .checkpoint import inspect,source_identity


def export_prefix(state):
    if state.contract['method']!='PREFIX_V2' or state.status!='STOPPED' or len(state.engine.records)!=8:
        raise Blocked('ONLY_SEALED_PREFIX8_EXPORT')
    snap=inspect(state.root)
    if sum(f['phase']=='INNER' for f in snap['fits'])>24 or any(f['status']=='STARTED' for f in snap['fits']):
        raise Blocked('UNKNOWN_PREFIX_COST')
    from .runner import environment_identity
    payload=dict(schema='SHARED_MEASURED_PREFIX8_V2',root=str(state.root),state_id=state.state_id,environment=environment_identity('PREFIX_V2'),
        checkpoint_sha=snap['checkpoint_sha256'],train_binding_sha=state.contract['train_binding_sha'],
        source_identity=source_identity(),dependencies=state.binding['dependencies'],seed=state.seed,
        dataset_id=state.contract['dataset_id'],records_sha=digest(state.engine.records),
        actual_prefix_estimator_invocations=state.engine.budget.model_invocations,
        actual_prefix_python_seconds=snap['active_seconds'],
        inner_fit_attempts=len(snap['fits']),candidate_ids=[r['candidate_id'] for r in state.engine.records])
    target=state.root/'PREFIX_MANIFEST.json'
    if target.exists():
        if read(target)!=payload:raise Blocked('PREFIX_EXPORT_DRIFT')
    else:write(target,payload)
    return dict(path=str(target),sha256=sha(target))


def verified_prefix(binding):
    if set(binding)!={'path','sha256'}:raise Blocked('PREFIX_BINDING_KEYS')
    path=safe(binding['path'])
    if sha(path)!=binding['sha256']:raise Blocked('PREFIX_MANIFEST_DRIFT')
    info=read(path)
    from .runner import environment_identity
    if safe(info['root'])!=path.parent or info['environment']!=environment_identity('PREFIX_V2'):
        raise Blocked('PREFIX_ENVIRONMENT_OR_ROOT_MISMATCH')
    if info['schema']!='SHARED_MEASURED_PREFIX8_V2' or info['source_identity']!=source_identity():raise Blocked('PREFIX_SOURCE_IDENTITY')
    snap=inspect(safe(info['root']))
    if snap['checkpoint_sha256']!=info['checkpoint_sha'] or snap['status']!='STOPPED' or len(snap['records'])!=8 or \
            digest(snap['records'])!=info['records_sha'] or snap['binding']['contract']['method']!='PREFIX_V2' or \
            snap['binding']['contract']['train_binding_sha']!=info['train_binding_sha']:
        raise Blocked('PREFIX_NOT_EXACT_SEALED8')
    if info['actual_prefix_estimator_invocations']!=snap['model_invocations'] or info['inner_fit_attempts']!=len(snap['fits']):
        raise Blocked('PREFIX_COST_DRIFT')
    return info,snap


def import_prefix(state,binding):
    info,snap=verified_prefix(binding)
    if state.engine.records or state.engine.budget.fits or state.contract['method']=='PREFIX_V2':raise Blocked('PREFIX_IMPORT_ONLY_EMPTY_ARM')
    expected=[c['candidate_id'] for c in state.engine.domain.initial(state.seed)]
    if info['candidate_ids']!=expected or info['train_binding_sha']!=state.contract['train_binding_sha'] or \
            info['dataset_id']!=state.contract['dataset_id'] or snap['binding']['training']!=state.training_identity or \
            snap['binding']['dependencies']!=state.binding['dependencies']:
        raise Blocked('PREFIX_DATA_SPLIT_DOMAIN_MISMATCH')
    def action():
        for i,r in enumerate(snap['records']):
            state.engine.domain.validate(r['candidate'])
            source=safe(Path(info['root'])/('candidate_%03d'%i))
            if read(source/'receipt.json')!=r:raise Blocked('PREFIX_RECEIPT_DRIFT')
            (state.root/source.name).mkdir()
            for relative,expected_sha in snap['evidence_files'].items():
                if not relative.startswith(source.name+'/'):continue
                original=safe(Path(info['root'])/relative);original.relative_to(safe(info['root']))
                if sha(original)!=expected_sha:raise Blocked('PREFIX_ARTIFACT_DRIFT')
                target=state.root/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original,target)
            state.registry[r['candidate_id']]=clone(r['candidate'])
            if r['status']=='VALID':
                state.engine.guard.record_evaluation(r['candidate_id'],'VALID',r['inner_metrics']['RMSE'],provenance='train_inner_cv',detail=r['evidence'])
                state.engine.guard.consider_proposal(r['candidate_id'])
            elif r['status']=='FAILED':
                state.engine.guard.record_evaluation(r['candidate_id'],'EVALUATION_FAILED',None,provenance='train_inner_cv',detail={'reason':r['reason']})
            else:raise Blocked('PREFIX_INCOMPLETE_CANDIDATE')
        state.engine.records=clone(snap['records'])
        state.engine.budget.fits=[dict(clone(f),shared_prefix=True,prefix_manifest_sha=binding['sha256']) for f in snap['fits']]
        state.engine.budget.model_invocations=0  # These original calls happened in PREFIX, not in this arm.
        write(state.root/'SHARED_PREFIX_BINDING.json',dict(binding=binding,info=info))
        event(state.root/'fit_ledger.jsonl','SHARED_PREFIX_IMPORT',prefix_binding=binding,
              logical_fit_attempts=len(snap['fits']),original_actual_invocations=snap['model_invocations'],new_estimator_invocations=0)
    state.transact('import_shared8',action)
