"""No sklearn/torch training. Explicit numerical protocol double."""
from types import SimpleNamespace
import numpy as np
from .common import Blocked, digest, event


class SyntheticFitPort:
    synthetic_only = True

    def __init__(self, fail=False, interrupt=False):
        self.calls = []
        self.fail = fail
        self.interrupt = interrupt

    def fit(self, budget, candidate, training, ids, identity, *, phase='INNER', svr_max_iter=200000):
        if training.synthetic is not True:
            raise Blocked('FIXTURE_REFUSES_REAL_DATA')
        self.calls.append(identity)
        row = dict(identity=identity, candidate_id=candidate['candidate_id'],
                   phase=phase, status='STARTED', training_ids=list(ids),
                   fixture=True, estimator_fit_invoked=False, transform_fits=[])
        budget.fits.append(row)
        event(budget.root/'fit_ledger.jsonl', 'SYNTHETIC_FIT_STARTED', **row)
        if self.interrupt and len(self.calls) == 1:
            raise KeyboardInterrupt('SYNTHETIC_UNKNOWN_INTERRUPTION')
        if self.fail and len(self.calls) == 1:
            row['status'] = 'FAILED'
            event(budget.root/'fit_ledger.jsonl', 'SYNTHETIC_FIT_FAILED', **row)
            raise RuntimeError('SYNTHETIC_KNOWN_NUMERICAL_FAILURE')
        row['status'] = 'COMPLETED'
        row['wall_seconds'] = 0.0
        event(budget.root/'fit_ledger.jsonl', 'SYNTHETIC_FIT_COMPLETED', **row)
        ix = {s: i for i, s in enumerate(training.ids)}
        center = float(np.mean([training.y[ix[s]] for s in ids]))
        offset = int(candidate['candidate_id'][:6], 16)/float(0xffffff) - .5
        return SimpleNamespace(predict=lambda X: np.full(len(X), center+offset),
                               metadata=lambda: dict(fixture='NO_REAL_ESTIMATOR',
                                                     training_ids=list(ids), candidate_sha=digest(candidate)))
