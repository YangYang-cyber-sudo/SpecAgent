"""One original instance budget. Fatal admission errors cannot be swallowed by Session."""
from .common import Blocked
from .runtime_contract import assert_capability
from .testing import SyntheticFitPort


class FitAdmission:
    def __init__(self, state, fixture=None):
        self.state = state
        self.fixture = fixture
        self.original_fit = state.engine.budget.fit
        self.fatal = None
        if fixture is not None and (type(fixture) is not SyntheticFitPort or not state.engine.training.synthetic):
            raise Blocked('FIXTURE_ONLY_ON_SYNTHETIC_TRAIN')

    def fit(self, candidate, training, ids, identity, *, phase='INNER', svr_max_iter=200000):
        import time
        start=time.process_time();before=len(self.state.engine.budget.fits)
        try:return self._fit(candidate,training,ids,identity,phase=phase,svr_max_iter=svr_max_iter)
        finally:
            if 'adaptive_options' in self.state.contract:
                from .common import event
                for row in self.state.engine.budget.fits[before:]:
                    row.update(process_cpu_seconds=time.process_time()-start,
                        gpu_compute_seconds='UNKNOWN' if self.state.contract['v24_options']['device']!='cpu' else 0.)
                    event(self.state.root/'fit_costs.jsonl','FIT_COST',identity=row['identity'],
                        process_cpu_seconds=row['process_cpu_seconds'],gpu_compute_seconds=row['gpu_compute_seconds'])

    def _fit(self, candidate, training, ids, identity, *, phase='INNER', svr_max_iter=200000):
        s = self.state
        try:
            if phase=='FINAL_REFIT':
                assert_capability(s.contract,'final_refit')
                if s.status!='STOPPED' or self.fixture is not None or training is not s.engine.training or \
                        list(ids)!=list(training.ids) or svr_max_iter not in (500000,1000000) or \
                        sum(r['phase']=='FINAL_REFIT' for r in s.engine.budget.fits)>=4 or \
                        not any(r['candidate_id']==candidate['candidate_id'] and r['status']=='VALID' for r in s.engine.records):
                    raise Blocked('FINAL_REFIT_ADMISSION')
                if any(r['identity']==identity for r in s.engine.budget.fits):raise Blocked('DUPLICATE_FIT_IDENTITY')
                s.engine.domain.validate(candidate)
                from .v24_registry import EXTRA
                if candidate['model'] in EXTRA:
                    from .v24_models import fit_extra
                    return fit_extra(s,candidate,training,ids,identity,phase,svr_max_iter)
                if candidate['model'] in ('PLSR','CNN1D'):
                    from .baselines import fit_registered
                    return fit_registered(s.engine.budget,candidate,training,ids,identity,phase,svr_max_iter)
                return self.original_fit(candidate,training,ids,identity,phase=phase,svr_max_iter=svr_max_iter)
            s.assert_active()
            if phase != 'INNER' or svr_max_iter != 200000 or training is not s.engine.training:
                raise Blocked('INNER_SCOPE_OR_SOLVER_DRIFT')
            matches = [i for i, f in enumerate(s.engine.inner)
                       if list(ids) == f['train_ids'] and identity == candidate['candidate_id']+':inner'+str(i)]
            if len(matches) != 1 or sum(r['phase']=='INNER' for r in s.engine.budget.fits) >= 72:
                raise Blocked('INNER_IDENTITY_OR_FIT_CAP')
            s.engine.domain.validate(candidate)
            if any(r['identity'] == identity for r in s.engine.budget.fits):
                raise Blocked('DUPLICATE_FIT_IDENTITY')
            if self.fixture is None:
                assert_capability(s.contract, 'real_fit')
        except Exception as exc:
            if not (phase=='FINAL_REFIT' and str(exc)=='SVR_NOT_CONVERGED'):
                self.fatal = str(exc)
            raise
        if self.fixture is not None:
            return self.fixture.fit(s.engine.budget, candidate, training, ids, identity,
                                    phase=phase, svr_max_iter=svr_max_iter)
        from .v24_registry import EXTRA
        if candidate['model'] in EXTRA:
            from .v24_models import fit_extra
            return fit_extra(s,candidate,training,ids,identity,phase,svr_max_iter)
        if candidate['model'] in ('PLSR','CNN1D'):
            from .baselines import fit_registered
            return fit_registered(s.engine.budget,candidate,training,ids,identity,phase,svr_max_iter)
        # Original estimator execution, admitted only by the distinct live contract.
        return self.original_fit(candidate, training, ids, identity, phase=phase,
                                 svr_max_iter=svr_max_iter)
