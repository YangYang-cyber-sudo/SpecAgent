"""Load pinned, unchanged numerical dependencies; never load historical runners."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def verify_frozen():
    manifest = json.loads((ROOT / 'REUSE_MANIFEST.json').read_text(encoding='utf-8'))
    for rel, entry in manifest['files'].items():
        path = (ROOT / rel).resolve()
        path.relative_to(ROOT / 'vendor')
        if hashlib.sha256(path.read_bytes()).hexdigest().upper() != entry['sha256']:
            raise RuntimeError('FROZEN_DEPENDENCY_DRIFT:' + rel)
    return manifest['files']


def load():
    verify_frozen()
    sys.path[:0] = [str(ROOT / 'vendor/v4'), str(ROOT / 'vendor/gp')]
    import specagent_v4
    import v3_optimizers
    import contracts
    for module, path in ((specagent_v4, ROOT/'vendor/v4/specagent_v4/__init__.py'),
                         (v3_optimizers, ROOT/'vendor/gp/v3_optimizers.py'),
                         (contracts, ROOT/'vendor/gp/contracts.py')):
        if Path(module.__file__).resolve() != path:
            raise RuntimeError('WRONG_FROZEN_IMPORT:' + module.__name__)
    name = '_study_production_v1_guard'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT/'vendor/selection_guard.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return SimpleNamespace(GP=v3_optimizers.JointPosterior,
                           Guard=sys.modules[name].BestSoFarGuard)


REUSED = load()
