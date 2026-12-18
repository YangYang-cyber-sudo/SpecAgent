"""Immutable commit point; interrupted uncommitted computation is never replayed."""
from contextlib import contextmanager
from pathlib import Path
from .common import Blocked, atomic_new, read, write, sha, digest, safe, ROOT


@contextmanager
def command_lock(root):
    lock = Path(root)/'COMMAND.lock'
    try:
        f = lock.open('x', encoding='ascii')
    except FileExistsError as exc:
        raise Blocked('CONCURRENT_OR_STALE_LOCK_NO_AUTOMATIC_CLEAR') from exc
    f.write('exclusive command; crash requires explicit inspection\n')
    f.flush()
    try:
        yield
    finally:
        f.close()
        lock.unlink()


def source_identity():
    return {p.relative_to(ROOT).as_posix(): sha(p)
            for p in sorted((ROOT/'study_runtime').glob('*.py'))}


def evidence_tree(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and p.relative_to(root).parts[0] not in ('checkpoints', 'operations')
            and p.name not in ('COMMAND.lock', 'FAILURE.json')}


def commit(state, op_id=None):
    import time
    clock=time.monotonic()
    snap = state.snapshot()
    result=_commit_snapshot(state.root,snap,op_id)
    if 'adaptive_options' in state.contract:
        from .research_v28 import timing
        timing(state.root,'CHECKPOINT',time.monotonic()-clock)
    return result


def _commit_snapshot(root,snap,op_id=None):
    """Native immutable append, also used by the explicitly checked source upgrade."""
    root=safe(root)
    snap=dict(snap);snap.pop('checkpoint_sha256',None)
    snap['operation_id'] = op_id
    snap['evidence_files'] = evidence_tree(root)
    snap['checkpoint_sha256'] = digest(snap)
    paths = list((root/'checkpoints').glob('commit_*.json'))
    atomic_new(root/'checkpoints'/('commit_%06d.json' % len(paths)), snap)
    return snap


def inspect(root):
    return _inspect_source(root,source_identity())


def inspect_reviewed_v21_for_upgrade(root):
    """No arbitrary expected hash/skip switch: only the exact reviewed old release."""
    from .legacy_v21_identity import LEGACY_SOURCE
    return _inspect_source(root,LEGACY_SOURCE)


def _inspect_source(root,expected_source):
    root = safe(root)
    paths = sorted((root/'checkpoints').glob('commit_*.json'))
    if not paths:
        raise Blocked('MISSING_CHECKPOINT')
    commits = [read(p) for p in paths]
    previous_revision = -1
    for snap in commits:
        h = snap.pop('checkpoint_sha256')
        if digest(snap) != h or snap['revision'] <= previous_revision:
            raise Blocked('CHECKPOINT_DIGEST_OR_ORDER')
        snap['checkpoint_sha256'] = h
        previous_revision = snap['revision']
    committed = {s['operation_id'] for s in commits if s['operation_id'] is not None}
    for start in (root/'operations').glob('*_STARTED.json'):
        if read(start)['operation_id'] not in committed:
            raise Blocked('UNKNOWN_INTERRUPTED_NO_AUTOMATIC_RETRAIN')
    last = commits[-1]
    if last['source_identity'] != expected_source:
        raise Blocked('PRODUCTION_SOURCE_DRIFT')
    for rel, expected in last['evidence_files'].items():
        path = safe(root/rel)
        path.relative_to(root)
        if sha(path) != expected:
            raise Blocked('CHECKPOINT_EVIDENCE_TAMPER:' + rel)
    return last
