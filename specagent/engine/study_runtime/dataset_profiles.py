"""PREP_V2 train-only bindings. No split generation, all-label reader or pickle loading."""
import importlib.util
from functools import lru_cache
import numpy as np
from .common import Blocked,ROOT,safe,sha,read,digest,clone
from specagent_v4.data import Data,verify_cell
from specagent_v4.numerical import axis_contract


@lru_cache(None)
def loader():
    spec=importlib.util.spec_from_file_location('_prep_v2_profiles',ROOT/'vendor/external_loader.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


NEW_PROFILES={k:clone(v) for k,v in loader().PROFILES.items()
              if k not in ('GASOLINE_PLS_60','WHEAT_OHPL_100')}
KNOWN_SOURCES={
 'CORN':{'corn.mat_.zip':'8A2D1A03648B6AD334CAAAFA5D8377BF945BA1477A5082C4963D705D07CCA795'},
 'MELAMINE':{'Melamine_Dataset.pkl':'61C6F9D26822C0073725357EEE1F6D44FAE72E11EE6C50BB03A133F7EEEBC2F0'},
 'OSSL':{'ossl_visnir_L0_v1.2.csv.gz':'E5A08C0DEDA182B7C123505C9F39ADF9F5C9F6313C0022E74C51BC1F10B27A83',
         'ossl_soillab_L1_v1.2.csv.gz':'29554A5AAB85E942373885D1F300C84CAA94E7888EE28F0F44A6D9CC7BCE80D9'}}


def train_bound(binding):
    if type(binding) is not dict or set(binding)!={'path','sha256'}:raise Blocked('PROFILE_FILE_BINDING')
    p=safe(binding['path'])
    if any('holdout' in s.lower() or s.lower().startswith(('final_','outer_truth')) for s in p.parts):
        raise Blocked('FINAL_INPUT_FORBIDDEN')
    if sha(p)!=binding['sha256']:raise Blocked('PROFILE_FILE_SHA')
    return p


def validate_profile_data(dataset_id,data,roster,snapshot):
    """Only frozen identities, never re-partition or infer a physical identity from row order."""
    p=NEW_PROFILES[dataset_id]
    if roster.get('schema')!='PROFILE_SOURCE_IDENTITY_V1' or roster.get('dataset_id')!=dataset_id:
        raise Blocked('SOURCE_IDENTITY_SCHEMA')
    required={'schema','dataset_id','sample_ids','group_ids','axis','channel_ids','axis_origin',
              'source_sha256','identity_evidence','recipe_by_id','instrument','spectrum_sha256'}
    if set(roster)!=required:raise Blocked('SOURCE_IDENTITY_KEYS')
    ids=roster['sample_ids'];groups=roster['group_ids']
    if len(ids)!=p['shape'][0] or len(set(ids))!=len(ids) or len(groups)!=len(ids) or any(type(s) is not str or not s for s in ids+groups):
        raise Blocked('SOURCE_POPULATION_IDENTITY')
    hashes=roster['spectrum_sha256'];seen={}
    if len(hashes)!=len(ids):raise Blocked('SOURCE_SPECTRUM_IDENTITIES')
    for h,g in zip(hashes,groups):
        if type(h) is not str or len(h)!=64 or any(c not in '0123456789ABCDEF' for c in h):raise Blocked('SOURCE_SPECTRUM_IDENTITIES')
        if h in seen and seen[h]!=g:raise Blocked('SOURCE_DUPLICATE_GROUP_MAP_LEAKAGE')
        seen[h]=g
    source_hashes=dict(zip(ids,hashes))
    if any(source_hashes.get(s)!=digest(row.tolist()) for s,row in zip(data.ids,data.X)):
        raise Blocked('SOURCE_TRAIN_ROW_IDENTITY_DRIFT')
    if roster['axis_origin']!=p['axis_origin'] or roster['axis']!=data.axis.tolist() or roster['channel_ids']!=list(data.channels):
        raise Blocked('SOURCE_AXIS_OR_CHANNEL_DRIFT')
    if len(data.axis)!=p['shape'][1] or data.target!=p['target'] or data.unit!=p['unit']:
        raise Blocked('PROFILE_TARGET_UNIT_SHAPE')
    segments=p.get('axis_segments')
    if data.axis_segments!=(tuple(tuple(v) for v in segments) if segments else None):raise Blocked('PROFILE_SEGMENTS_DRIFT')
    axis_contract(data.axis,data.channels,data.channels,data.axis_segments)
    if segments:
        # Source-rounded coordinates are retained; this is a range sanity check,
        # not a replacement of native coordinates with a synthetic grid.
        endpoints=[data.axis[0],data.axis[224],data.axis[225],data.axis[-1]]
        if not np.allclose(endpoints,[5545.77,6254.17,6595.72,6975.22],rtol=0,atol=.02):raise Blocked('MELAMINE_SOURCE_AXIS_RANGE')
    elif not np.array_equal(data.axis,np.linspace(*p['axis'],p['shape'][1])):
        raise Blocked('PROFILE_AXIS_DRIFT_NO_REPLACEMENT')
    if snapshot.get('schema')!='PROFILE_FROZEN_TRAIN_SPLIT_V1' or snapshot.get('dataset_id')!=dataset_id or snapshot.get('protocol_id')!=p['protocol']:
        raise Blocked('FROZEN_PROFILE_PROTOCOL')
    if set(snapshot)!={'schema','dataset_id','protocol_id','cell','excluded_ids','excluded_groups','heldout_recipe'}:
        raise Blocked('TRAIN_SPLIT_KEYS_NO_TRUTH')
    cell=snapshot['cell']
    if set(cell)!={'seed','fold','train_ids','validation_ids','inner'} or cell['validation_ids'] or cell['seed'] not in (42,43,44):
        raise Blocked('TRAIN_ONLY_FROZEN_CELL')
    if type(cell['fold']) is not int or not 0<=cell['fold']<(4 if segments else 5) or len(cell['inner'])!=3 or \
            any(set(f)!={'train_ids','validation_ids'} for f in cell['inner']):raise Blocked('FROZEN_FOLD_KEYS_OR_INDEX')
    excluded=snapshot['excluded_ids'];eg=snapshot['excluded_groups'];gm=dict(zip(ids,groups))
    if len(excluded)!=len(set(excluded)) or set(data.ids)&set(excluded) or set(data.ids)|set(excluded)!=set(ids):
        raise Blocked('FROZEN_POPULATION_COVERAGE')
    if list(data.ids)!=cell['train_ids'] or any(gm[s]!=g for s,g in zip(data.ids,data.groups)) or set(eg)!={gm[s] for s in excluded} or set(data.groups)&set(eg):
        raise Blocked('FROZEN_ENTITY_OR_GROUP_LEAKAGE')
    if p['group_semantics']=='RECIPE_DOMAIN':
        recipes=roster['recipe_by_id']
        if set(recipes)!=set(ids) or {r:list(recipes.values()).count(r) for r in p['recipes']}!=p['recipes']:
            raise Blocked('MELAMINE_RECIPE_COUNTS_R862_MUST_BE_472')
        heldout=snapshot['heldout_recipe']
        if heldout not in p['recipes'] or set(excluded)!={s for s in ids if recipes[s]==heldout} or any(gm[s]!=recipes[s] for s in ids):
            raise Blocked('MELAMINE_RECIPE_ISOLATION')
    elif snapshot['heldout_recipe'] is not None or roster['recipe_by_id']:
        raise Blocked('UNDECLARED_RECIPE_METADATA')
    if p['group_semantics']=='CORN_SHARED_PHYSICAL_SAMPLE':
        if roster['instrument']!=p['instrument'] or len(set(groups))!=80 or ids!=groups:raise Blocked('CORN_PHYSICAL_IDENTITY')
        # Evidence must explicitly identify the shared entity keys and identical
        # split across instruments; no implicit row-index pairing is accepted.
        proof=read(train_bound(roster['identity_evidence']))
        if set(proof)!={'schema','physical_ids','instruments','mapping_basis','inner_sha256','train_physical_ids'} or \
                proof.get('schema')!='CORN_SHARED_ENTITY_MAP_V1' or proof.get('physical_ids')!=groups or \
                proof.get('instruments')!=['m5','mp5','mp6'] or proof.get('mapping_basis')=='ROW_ORDER_ASSUMED' or \
                not proof.get('mapping_basis') or proof.get('inner_sha256')!=digest(cell['inner']) or \
                proof.get('train_physical_ids')!=list(data.groups):raise Blocked('CORN_ENTITY_MAPPING_OR_SAME_FOLDS_UNVERIFIED')
    elif roster['instrument'] is not None:raise Blocked('UNDECLARED_INSTRUMENT')
    if p['group_semantics']=='LAYER_UUID' and (ids!=groups or len(set(groups))!=3740):raise Blocked('OSSL_LAYER_UUID_IDENTITY')
    data.validate();verify_cell(data,cell)
    return cell


def prepare_profile_binding(task,seed,*,return_data=False):
    required={'schema','dataset_id','target','unit','reference_basis','group_semantics','train','split_snapshot',
              'source_identity','rights_evidence','source_evidence','profile_sha256','seeds','exposure'}
    if set(task)!=required or task['schema']!='profile_development_task_v1' or seed not in (42,43,44) or task['seeds']!=[42,43,44]:
        raise Blocked('PROFILE_TASK_KEYS_TRAIN_ONLY')
    p=NEW_PROFILES[task['dataset_id']]
    if task['profile_sha256']!=digest(p) or (task['target'],task['unit'],task['group_semantics'])!=(p['target'],p['unit'],p['group_semantics']):
        raise Blocked('PROFILE_BINDING_DRIFT')
    if not task['reference_basis'] or task['exposure']!='DEVELOPMENT_ONLY_FINAL_SEALED':raise Blocked('DEVELOPMENT_SCOPE_REQUIRED')
    # Hash-only source provenance stays in this process; no original full-label
    # archive is opened. An independently prepared train-only packet is required.
    source=read(train_bound(task['source_evidence']));train_bound(task['rights_evidence'])
    roster=read(train_bound(task['source_identity']));snap=read(train_bound(task['split_snapshot']))
    if set(source)!={'source_sha256','origin','preparation_sha256'} or source.get('source_sha256')!=roster.get('source_sha256') or not source.get('origin') or \
            not isinstance(source.get('source_sha256'),dict) or not source['source_sha256']:
        raise Blocked('SOURCE_PROVENANCE_REQUIRED')
    if any(type(h) is not str or len(h)!=64 or any(c not in '0123456789ABCDEF' for c in h) for h in source['source_sha256'].values()):
        raise Blocked('SOURCE_SHA256_REQUIRED')
    for prefix,known in KNOWN_SOURCES.items():
        if task['dataset_id'].startswith(prefix) and any(source['source_sha256'].get(k)!=v for k,v in known.items()):
            raise Blocked('PREP_V2_SOURCE_SHA_DRIFT')
    train_bound(roster['identity_evidence'])
    with np.load(train_bound(task['train']),allow_pickle=False) as a:
        if set(a.files)!={'X','y','sample_ids','group_ids','axis','channel_ids'}:raise Blocked('TRAIN_PACKET_KEYS_NO_OUTER_TRUTH')
        data=Data(a['X'].copy(),a['y'].copy(),tuple(a['sample_ids'].tolist()),tuple(a['group_ids'].tolist()),
            a['axis'].copy(),tuple(a['channel_ids'].tolist()),task['target'],task['unit'],False,
            tuple(tuple(v) for v in p['axis_segments']) if p.get('axis_segments') else None)
    cell=validate_profile_data(task['dataset_id'],data,roster,snap)
    if cell['seed']!=seed:raise Blocked('FROZEN_SEED_NOT_REQUESTED_SEED')
    from .train_view import validate_train_view
    identity=validate_train_view(data,cell)
    binding=dict(schema='PROFILE_TRAIN_BINDING_V1',dataset_id=task['dataset_id'],source=clone(task),
        cell=cell,identity=identity,profile_sha256=digest(p),axis_channel_ids=list(data.channels))
    return (binding,data,cell) if return_data else binding


def load_profile_binding(binding,contract):
    if digest(binding)!=contract['train_binding_sha']:raise Blocked('PROFILE_TRAIN_BINDING_SHA')
    observed,data,cell=prepare_profile_binding(binding['source'],contract['seed'],return_data=True)
    if observed!=binding:raise Blocked('PROFILE_TRAIN_BINDING_DRIFT')
    return data.subset(data.ids),cell


def make_task(dataset_id,train,split_snapshot,source_identity,rights,source_evidence,reference_basis):
    """Bind existing custodian-approved train-only assets, never make new folds."""
    p=NEW_PROFILES[dataset_id]
    def binding(path):
        path=safe(path)
        return dict(path=str(path),sha256=sha(path))
    return dict(schema='profile_development_task_v1',dataset_id=dataset_id,target=p['target'],unit=p['unit'],
        reference_basis=reference_basis,group_semantics=p['group_semantics'],train=binding(train),
        split_snapshot=binding(split_snapshot),source_identity=binding(source_identity),rights_evidence=binding(rights),
        source_evidence=binding(source_evidence),profile_sha256=digest(p),seeds=[42,43,44],exposure='DEVELOPMENT_ONLY_FINAL_SEALED')
