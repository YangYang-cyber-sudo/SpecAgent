"""Strict train-only adapter; existing accepted loader reused for live development."""
import numpy as np
from .common import Blocked, digest, sha, safe, within, ROOT
from .runtime_contract import validate_contract, assert_capability
from specagent_v4.data import Data, verify_cell
from specagent_v4.numerical import axis_contract


def view_identity(data, cell):
    result=dict(dataset_values_sha=digest(dict(X=data.X.tolist(), y=data.y.tolist())),
                ordered_ids_sha=digest(list(data.ids)), groups_sha=digest(list(data.groups)),
                axis_sha=digest(data.axis.tolist()), channels_sha=digest(list(data.channels)),
                inner_sha=digest(cell['inner']), cell_sha=digest(cell),
                target=data.target, unit=data.unit, synthetic=data.synthetic)
    if data.axis_segments is not None:result['axis_segments']=[list(s) for s in data.axis_segments]
    return result


def validate_train_view(data, cell, expected=None):
    if type(data) is not Data or set(data.__dict__) != set(Data.__dataclass_fields__):
        raise Blocked('EXPLICIT_TRAIN_DATA_ONLY')
    if set(cell) != {'seed', 'fold', 'train_ids', 'validation_ids', 'inner'} or cell['validation_ids']:
        raise Blocked('NO_OUTER_MEMBERS_IN_SESSION')
    data.validate()
    verify_cell(data, cell)
    result = view_identity(data, cell)
    if expected is not None and result != expected:
        raise Blocked('TRAIN_VIEW_IDENTITY_MISMATCH')
    return result


def load_train_view(binding, contract, *, synthetic_fixture=False):
    validate_contract(contract)
    if set(binding) != {'path', 'sha256', 'cell', 'identity', 'axis_channel_ids'}:
        raise Blocked('TRAIN_BINDING_KEYS_NO_QUERY_OR_TRUTH')
    path = safe(binding['path'])
    if not synthetic_fixture:
        assert_capability(contract, 'real_data')  # Before opening any real packet.
    elif not within(path, ROOT/'verification'):
        raise Blocked('SYNTHETIC_FIXTURE_PATH_ONLY')
    if sha(path) != binding['sha256']:
        raise Blocked('TRAIN_PACKET_SHA')
    with np.load(path, allow_pickle=False) as a:
        if set(a.files) != {'X', 'y', 'sample_ids', 'group_ids', 'axis', 'channel_ids'}:
            raise Blocked('TRAIN_PACKET_KEYS')
        d = Data(a['X'].copy(), a['y'].copy(), tuple(a['sample_ids'].tolist()),
                 tuple(a['group_ids'].tolist()), a['axis'].copy(), tuple(a['channel_ids'].tolist()),
                 binding['identity']['target'], binding['identity']['unit'], synthetic_fixture)
    axis_contract(d.axis, d.channels, binding['axis_channel_ids'])
    validate_train_view(d, binding['cell'], binding['identity'])
    return d.subset(d.ids), binding['cell']


def prepare_development_views(*args, **kwargs):
    raise Blocked('PREPARE_REAL_DATA_NOT_AUTHORIZED_IN_THIS_RELEASE')


def prepare_live_binding(task,seed,*,return_data=False):
    """Reuse the accepted train-only loader. Never call its prepare/read_packet APIs."""
    import importlib.util
    from .frozen import verify_frozen
    verify_frozen()
    from .dataset_profiles import NEW_PROFILES,prepare_profile_binding
    if task.get('dataset_id') in NEW_PROFILES:
        return prepare_profile_binding(task,seed,return_data=return_data)
    if task.get('dataset_id') not in ('GASOLINE_PLS_60','WHEAT_OHPL_100') or seed not in (42,43,44):
        raise Blocked('ONLY_GASOLINE_WHEAT_DEVELOPMENT')
    # Remove all final/query references before invoking even the train-only loader.
    keys=('schema','dataset_id','target','unit','reference_basis','rights_evidence','group_semantics',
          'train','seeds','exposure','source_provenance')
    source={k:task[k] for k in keys}
    for b in (source['train'],source['source_provenance']['split_snapshot'],source['rights_evidence']):
        path=safe(b['path'])
        if any('holdout' in part.lower() or part.lower().startswith('final_') for part in path.parts):
            raise Blocked('FINAL_INPUT_PATH_FORBIDDEN')
    spec=importlib.util.spec_from_file_location('_live_accepted_external',ROOT/'vendor/external_loader.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    data,cells=module.load_train(source)
    cell=next(c for c in cells if c['seed']==seed)
    if data.synthetic:raise Blocked('REAL_BINDING_REFUSES_SYNTHETIC')
    identity=validate_train_view(data,cell)
    profile=module.PROFILES[source['dataset_id']]
    if len(data.axis)!=profile['shape'][1] or list(data.axis)!=np.linspace(*profile['axis'],profile['shape'][1]).tolist():
        raise Blocked('NATIVE_AXIS_PROFILE_DRIFT')
    if source['group_semantics']=='SAMPLE_LEVEL_CV' and tuple(data.ids)!=tuple(data.groups):
        raise Blocked('SAMPLE_KEYS_NOT_PHYSICAL_GROUPS')
    binding=dict(schema='LIVE_TRAIN_BINDING_V1',dataset_id=source['dataset_id'],source=source,cell=cell,identity=identity,
                original_task_sha=digest(task),axis_channel_ids=list(data.channels))
    return (binding,data,cell) if return_data else binding


def load_live_binding(binding,contract):
    assert_capability(contract,'real_data')
    if binding.get('schema')=='PROFILE_TRAIN_BINDING_V1':
        from .dataset_profiles import load_profile_binding
        return load_profile_binding(binding,contract)
    if binding.get('schema')!='LIVE_TRAIN_BINDING_V1' or digest(binding)!=contract['train_binding_sha']:
        raise Blocked('LIVE_TRAIN_BINDING_DRIFT')
    # Original task digest is provenance only; never reconstruct query or final paths.
    observed,data,cell=prepare_live_binding(binding['source'],contract['seed'],return_data=True)
    for key in ('dataset_id','source','cell','identity','axis_channel_ids'):
        if observed[key]!=binding[key]:raise Blocked('LIVE_TRAIN_IDENTITY_OR_SPLIT_DRIFT:'+key)
    validate_train_view(data,binding['cell'],binding['identity'])
    return data.subset(data.ids),binding['cell']
