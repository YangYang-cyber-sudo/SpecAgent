import copy
import time
from .common import Blocked, ROOT, REUSED, clone, digest, write, read, event, new_output
from .runtime_contract import validate_contract
from .train_view import validate_train_view
from .frozen import verify_frozen
from .budget import FitAdmission
from . import checkpoint
from specagent_v4.engine import Session


class ProductionState:
    """One original engine; immutable zero-fit and explicit live-development profiles."""

    def __init__(self, training, cell, output, contract, *, fixture=None, seed=4242,train_binding=None):
        if type(seed) is not int:
            raise Blocked('ALGORITHM_SEED_TYPE')
        self.contract = validate_contract(contract)
        self.training_identity = validate_train_view(training, cell)
        if not training.synthetic and self.contract['profile']!='LIVE_CONTROLLED_V2':
            raise Blocked('REAL_DATA_NOT_AUTHORIZED_THIS_STAGE')
        if self.contract['profile']=='LIVE_CONTROLLED_V2' and (seed!=self.contract['seed'] or cell['seed']!=seed):
            raise Blocked('LIVE_SEED_MISMATCH')
        if self.contract['profile']=='LIVE_CONTROLLED_V2' and (not train_binding or
                digest(train_binding)!=self.contract['train_binding_sha'] or train_binding['identity']!=self.training_identity or
                train_binding['cell']!=cell or train_binding['dataset_id']!=self.contract['dataset_id']):
            raise Blocked('LIVE_SESSION_TRAIN_BINDING')
        self.root = new_output(output)
        for d in ('checkpoints', 'operations', 'requests'):
            (self.root/d).mkdir()
        from .v24_policy import V24Session,assert_recipe_inner
        if 'v24_options' in self.contract:
            assert_recipe_inner(training,cell,self.contract['dataset_id'])
            self.engine = V24Session(training.subset(training.ids), clone(cell), self.root, 24, REUSED,self.contract['v24_options']['selection'])
        else:self.engine = Session(training.subset(training.ids), clone(cell), self.root, 24, REUSED)
        self.seed = seed
        from .controlled_domain import attach
        attach(self)
        if 'adaptive_options' in self.contract:self.engine.active_selection=clone(self.contract['adaptive_options']['selection'])
        self.revision = 0
        self.status = 'ACTIVE'
        self.cursor = None
        self.registry = {}
        self.cancelled_plans = []
        self.applied = {}
        self.requests = {}
        self.usage = []
        self.gp_cost = dict(gp_conditionings=0, gp_wall_seconds=0.)
        self.elapsed_prior = 0.
        self.started = time.monotonic()
        self.binding = dict(contract=self.contract, seed=seed, training=self.training_identity,
                            dependencies={r: v['sha256'] for r,v in verify_frozen().items()})
        self.state_id = digest(self.binding)
        self.admission = FitAdmission(self, fixture)
        self.engine.budget.fit = self.admission.fit
        self.fault_at = None
        write(self.root/'STATE_BINDING.json', dict(self.binding, state_id=self.state_id))
        checkpoint.commit(self)

    def assert_active(self):
        if self.status != 'ACTIVE':
            raise Blocked('STATE_' + self.status)
        validate_contract(self.contract)
        if self.seed!=self.binding['seed'] or self.contract!=self.binding['contract']:
            raise Blocked('SESSION_BINDING_DRIFT')
        if self.admission.fatal:
            raise Blocked('ADMISSION_FATAL:' + self.admission.fatal)
        if self.active_seconds() >= self.contract['max_seconds']:
            raise Blocked('CELL_WALL_CAP')
        if sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file()) >= self.contract['max_output_bytes']:
            raise Blocked('OUTPUT_CAP')

    def active_seconds(self):
        return self.elapsed_prior + time.monotonic() - self.started

    def snapshot(self):
        b = self.engine.budget
        return clone(dict(state_id=self.state_id, binding=self.binding, revision=self.revision,
                          status=self.status, records=self.engine.records, registry=self.registry,
                          guard=self.engine.guard.state(), active_selection=getattr(self.engine,'active_selection',None), fits=b.fits, model_invocations=b.model_invocations,
                          transform_counts=b.transform_counts, cursor=self.cursor, cancelled_plans=self.cancelled_plans,
                          applied=self.applied, requests=self.requests, usage=self.usage, gp_cost=self.gp_cost,
                          active_seconds=self.active_seconds(), source_identity=checkpoint.source_identity()))

    def counts(self):
        fits = self.engine.budget.fits
        # A file request can already have been executed outside this process.
        # No uploaded RAW is NOT evidence of zero remote calls/tokens.
        unknown_llm=bool(self.usage or self.requests)
        return dict(candidate_attempts=len(self.engine.records), candidates_remaining=24-len(self.engine.records),
                    inner_fit_attempts=sum(r['phase']=='INNER' for r in fits),
                    shared_prefix_fit_attempts=sum(r.get('shared_prefix',False) for r in fits),
                    new_inner_fit_attempts=sum(r['phase']=='INNER' and not r.get('shared_prefix',False) for r in fits),
                    fits_remaining=72-sum(r['phase']=='INNER' for r in fits),
                    fixture_fit_events=sum(bool(r.get('fixture')) for r in fits),
                    real_estimator_invocations=self.engine.budget.model_invocations,
                    completed_fixture_fits=sum(bool(r.get('fixture')) and r['status']=='COMPLETED' for r in fits),
                    failed_fit_attempts=sum(r['status']=='FAILED' for r in fits),
                    final_refit_attempts=sum(r['phase']=='FINAL_REFIT' for r in fits),
                    unknown_fit_attempts=sum(r['status']=='STARTED' for r in fits),
                    observed_submissions=len(self.usage), provider_call_count=None if unknown_llm else 0,
                    total_tokens=None if unknown_llm else 0, cost_status='UNKNOWN' if unknown_llm else 'NOT_APPLICABLE',
                    token_cap_enforced=False, active_python_seconds=self.active_seconds(), gp=clone(self.gp_cost))

    def transact(self, kind, fn):
        with checkpoint.command_lock(self.root):
            self.assert_active()
            # Check for orphan operations before any action, not merely on restore.
            latest=checkpoint.inspect(self.root)
            if latest['revision']!=self.revision or latest['state_id']!=self.state_id:
                raise Blocked('STALE_SESSION_NO_EXECUTION')
            op = '%06d_%s' % (self.revision+1, kind)
            start = self.root/'operations'/(op+'_STARTED.json')
            write(start, dict(operation_id=op, before_revision=self.revision, before_counts=self.counts()))
            try:
                if self.fault_at == 'after_start':
                    raise KeyboardInterrupt('INJECTED_AFTER_START')
                result = fn()
                if self.admission.fatal:
                    raise Blocked('ADMISSION_FATAL:' + self.admission.fatal)
                if self.fault_at == 'before_commit':
                    raise KeyboardInterrupt('INJECTED_BEFORE_COMMIT')
                self.revision += 1
                snap = checkpoint.commit(self, op)
                if self.fault_at == 'after_commit':
                    raise KeyboardInterrupt('INJECTED_AFTER_COMMIT')
                write(self.root/'operations'/(op+'_COMPLETED.json'), dict(operation_id=op, checkpoint_sha=snap['checkpoint_sha256']))
                return result
            except BaseException as exc:
                self.status = 'BLOCKED_UNKNOWN'
                event(self.root/'failure_ledger.jsonl', 'BLOCKED', operation_id=op,
                      exception=type(exc).__name__, reason=str(exc), counts=self.counts(), no_automatic_retry=True)
                raise

    def evaluate(self, candidate, *, source='ENGINEERING_MANUAL', after=None):
        self.assert_active()
        if self.admission.fixture is None and self.contract['profile']!='LIVE_CONTROLLED_V2':
            raise Blocked('REAL_ESTIMATOR_FITS_NOT_AUTHORIZED')
        if len(self.engine.records) >= 24 or len(self.engine.budget.fits)+3 > 72:
            raise Blocked('SHARED_24_72_CAP')
        if not callable(candidate):
            self.engine.domain.validate(candidate)
            if self.engine.has(candidate['candidate_id']):
                raise Blocked('DUPLICATE_CANDIDATE')
        def action():
            from .adaptive import enabled,record_cost,utc
            clock=time.monotonic();cpu=time.process_time();started_utc=utc()
            c = candidate() if callable(candidate) else candidate
            self.engine.domain.validate(c)
            if self.engine.has(c['candidate_id']):
                raise Blocked('DUPLICATE_CANDIDATE')
            self.registry[c['candidate_id']] = clone(c)
            record = self.engine.evaluate(clone(c))
            if record['status'] == 'FAILED' and record.get('reason') not in ('SYNTHETIC_KNOWN_NUMERICAL_FAILURE','SVR_NOT_CONVERGED'):
                raise Blocked('FATAL_CANDIDATE_FAILURE:' + record.get('reason', 'UNKNOWN'))
            if after:
                after()
            if enabled(self):record_cost(self,len(self.engine.records)-1,clock,cpu,started_utc)
            if source != 'BO':
                self.cursor = None
            return clone(record)
        return self.transact('candidate', action)

    def stop(self):
        def action():
            from .adaptive import selected_id,enabled,selection_snapshot,utc
            reason='MAX_CANDIDATE_BUDGET' if len(self.engine.records)>=24 else 'EXPLICIT_STOP'
            seal = self.engine.seal(reason) if selected_id(self) else None
            self.status = 'STOPPED'
            best=next((r for r in self.engine.records if r['candidate_id']==selected_id(self)),None)
            write(self.root/'FINAL_RESULT.json',dict(schema='SCIENTIFIC_DEVELOPMENT_RESULT_V2',status='STOPPED',
                scope='SELECTION_INNER_CV_NOT_INDEPENDENT_GENERALIZATION',
                selected_configuration=best['candidate'] if best else None,
                measured_inner_metrics=best['inner_metrics'] if best else None,
                completed_utc=utc(),stop_reason=reason,
                adaptive_selection=selection_snapshot(self) if enabled(self) else None,
                selection_policy=getattr(self.engine,'active_selection',self.contract.get('v24_options',{}).get('selection','POOLED_RMSE_V1')),
                selection_score=self.engine.selection(best)['score'] if best and hasattr(self.engine,'selection') and not enabled(self) else None,
                counts=self.counts(),request_ids=list(self.requests),
                scientific_hypotheses_status='OPERATIONAL_RATIONALE_NOT_CAUSAL_VALIDATION',
                final_holdout='NOT_READ',selection_seal=seal))
            return seal
        return self.transact('stop', action)

    @classmethod
    def restore(cls, root, training, cell, contract, *, fixture=None):
        from .common import safe
        root = safe(root)
        with checkpoint.command_lock(root):
            snap = checkpoint.inspect(root)
            c = validate_contract(contract)
            identity = validate_train_view(training, cell)
            expected = dict(contract=c, seed=snap['binding']['seed'], training=identity,
                            dependencies={r:v['sha256'] for r,v in verify_frozen().items()})
            if snap['binding'] != expected or snap['state_id'] != digest(expected):
                raise Blocked('RESTORE_BINDING_MISMATCH')
            if len(snap['records']) > 24 or sum(f['phase']=='INNER' for f in snap['fits'])>72 or sum(f['phase']=='FINAL_REFIT' for f in snap['fits'])>4 or any(r['status']=='STARTED' for r in snap['fits']):
                raise Blocked('RESTORE_UNKNOWN_OR_BUDGET')
            s = cls.__new__(cls)
            s.root, s.contract, s.training_identity = root, c, identity
            s.binding, s.state_id, s.seed = expected, snap['state_id'], expected['seed']
            from .v24_policy import V24Session,assert_recipe_inner
            if 'v24_options' in c:
                assert_recipe_inner(training,cell,c['dataset_id'])
                s.engine = V24Session(training.subset(training.ids), clone(cell), root, 24, REUSED,c['v24_options']['selection'])
            else:s.engine=Session(training.subset(training.ids), clone(cell), root, 24, REUSED)
            s.seed=expected['seed']
            from .controlled_domain import attach
            attach(s)
            if 'adaptive_options' in c:
                from .adaptive import validate_selection
                s.engine.active_selection=validate_selection(snap.get('active_selection'),c['dataset_id'])
            s.engine.records = clone(snap['records'])
            if len({r['candidate_id'] for r in s.engine.records}) != len(s.engine.records):
                raise Blocked('RESTORE_DUPLICATE_RECORD')
            for i, record in enumerate(s.engine.records):
                s.engine.domain.validate(record['candidate'])
                if record['candidate_id'] != record['candidate']['candidate_id'] or read(root/('candidate_%03d' % i)/'receipt.json') != record:
                    raise Blocked('RESTORE_RECORD_ARTIFACT_MISMATCH')
            identities = set()
            for fit in snap['fits']:
                matches = [r for r in s.engine.records if r['candidate_id']==fit['candidate_id']]
                folds = [i for i,f in enumerate(cell['inner']) if list(fit['training_ids'])==f['train_ids'] and
                         fit['identity']==fit['candidate_id']+':inner'+str(i)]
                final_ok=(fit['phase']=='FINAL_REFIT' and list(fit['training_ids'])==list(training.ids) and
                          fit['identity'].startswith('FINAL_REFIT_') and snap['status']=='DEPLOYED')
                if len(matches)!=1 or (not final_ok and (len(folds)!=1 or fit['phase']!='INNER')) or fit['identity'] in identities:
                    raise Blocked('RESTORE_FIT_IDENTITY')
                identities.add(fit['identity'])
            if sum(r['fit_episodes'] for r in s.engine.records) != sum(f['phase']=='INNER' for f in snap['fits']):
                raise Blocked('RESTORE_FIT_ARITHMETIC')
            g = s.engine.guard
            # Replay the immutable public guard ledger and proposal stream exactly.
            # Original Session records one proposal immediately after each evaluation.
            ledger = snap['guard']['ledger']
            decisions = snap['guard']['decisions']
            di = 0
            for row in ledger:
                g.record_evaluation(row['candidate_id'], row['state'], row['score'],
                                    provenance=row['provenance'], detail=row['detail'])
                if row['state'] == 'VALID':
                    if di >= len(decisions):
                        raise Blocked('RESTORE_GUARD_DECISION_COUNT')
                    d = decisions[di]
                    g.consider_proposal(d['proposed_candidate_id'], llm_text=d['llm_text_excerpt'])
                    di += 1
            if g.state() != snap['guard']:
                raise Blocked('RESTORE_GUARD_MISMATCH')
            if len(ledger)!=len(s.engine.records) or di!=len(decisions):
                raise Blocked('RESTORE_GUARD_LEDGER_COUNT')
            b = s.engine.budget
            b.fits, b.model_invocations, b.transform_counts = clone(snap['fits']), snap['model_invocations'], clone(snap['transform_counts'])
            b.start = time.monotonic() - snap['active_seconds']
            for key in ('revision', 'status', 'cursor', 'registry', 'cancelled_plans', 'applied', 'requests', 'usage', 'gp_cost'):
                setattr(s, key, clone(snap[key]))
            s.elapsed_prior, s.started = snap['active_seconds'], time.monotonic()
            s.admission = FitAdmission(s, fixture)
            b.fit = s.admission.fit
            s.fault_at = None
            return s

    def run_final_refit(self, *args, **kwargs):
        from .evaluator import refit_development
        return refit_development(self)
