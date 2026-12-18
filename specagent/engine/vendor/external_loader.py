"""Custodian preparation only. Actual CSV/axis/group/evidence bytes required."""
import csv
from pathlib import Path
import numpy as np
from specagent_v4.common import Blocked,read,write,sha,digest,bound,safe,within
from specagent_v4.data import Data,group_folds,verify_cell

PROFILES={
 'GASOLINE_PLS_60':dict(shape=[60,401],target='octane',axis=[900.,1700.],unit='octane_number',
    source='https://search.r-project.org/CRAN/refmans/pls/html/gasoline.html'),
 'WHEAT_OHPL_100':dict(shape=[100,701],target='protein',axis=[1100.,2500.],unit='SOURCE_NATIVE_REFERENCE_VALUE',
    source='https://search.r-project.org/CRAN/refmans/OHPL/html/wheat.html')}

# PREP_V2 profiles describe the source population, NOT a new training split.
# The old two-profile loader path below is unchanged; new tasks use the bound
# development-only adapter in study_runtime.dataset_profiles.
PROFILES.update({
 'TECATOR_NIT_215':dict(shape=[215,100],target='fat',axis=[850.,1049.],unit='percent_fat',
    axis_unit='nm',axis_origin='PREP_PARSE_TECATOR_LINSPACE_850_1049_NOT_NATIVE_INSTRUMENT_GRID',
    protocol='TECATOR_GROUPED_CV_V1',group_semantics='EXACT_DUPLICATE_CLUSTER',
    source='http://lib.stat.cmu.edu/datasets/tecator'),
 **{('CORN_80X700_'+instrument.upper()):dict(shape=[80,700],target='protein',axis=[1100.,2498.],unit='percent_protein',
    axis_unit='nm',axis_origin='OFFICIAL_DOCUMENTATION_NOT_NATIVE_AXIS',instrument=instrument,
    protocol='CORN_PER_INSTRUMENT_5FOLD_V1',group_semantics='CORN_SHARED_PHYSICAL_SAMPLE',
    source='https://eigenvector.com/resources/data-sets/') for instrument in ('m5','mp5','mp6')},
 'MELAMINE_TURBIDITY':dict(shape=[8127,346],target='turbidity_point',axis=[5545.765,6975.218],unit='degC',
    axis_unit='cm^-1',axis_origin='SOURCE_CHANNEL_COORDINATES',axis_segments=[[0,225],[225,346]],
    protocol='MELAMINE_RECIPE_HOLDOUT_V1',group_semantics='RECIPE_DOMAIN',
    recipes={'R562':3032,'R568':733,'R861':3890,'R862':472},
    upstream_readme_R862=462,source='https://github.com/RNL1/Melamine-Dataset'),
 'OSSL_VISNIR_CLAY_ICRAF_V12':dict(shape=[3740,1076],target='clay',axis=[350.,2500.],unit='percent_clay',
    axis_unit='nm',axis_origin='SOURCE_COLUMN_NAMES',protocol='OSSL_ICRAF_CLAY_5FOLD_V1',group_semantics='LAYER_UUID',
    source='https://storage.googleapis.com/soilspec4gg-public/')})


def _sample_review(data):
    """Screen ALL sample pairs before inner/holdout splitting, not labels.

    A flag is a suspicion requiring review, not proof of a physical replicate.
    No automatic merge/deletion or target-dependent threshold changes.
    """
    X=data.X; center=X-X.mean(axis=1,keepdims=True); norm=np.linalg.norm(center,axis=1)
    z=center/np.maximum(norm[:,None],1e-12); flags=[]
    for i in range(len(X)):
        for j in range(i):
            exact=np.array_equal(X[i],X[j]); raw_close=np.allclose(X[i],X[j],rtol=1e-10,atol=1e-12)
            distance=float(np.linalg.norm(z[i]-z[j]))
            if exact or raw_close or (norm[i]>1e-12 and norm[j]>1e-12 and distance<=1e-5):
                flags.append(dict(sample_a=data.ids[j],sample_b=data.ids[i],exact=exact,raw_close=bool(raw_close),normalized_distance=distance))
    return dict(schema='sample_level_duplicate_review_v1',mode='SAMPLE_LEVEL_CV',physical_groups_verified=False,
        scope='ALL_SOURCE_PAIRS_INCLUDING_POTENTIAL_INNER_FOLD_CROSSINGS',pairs_checked=len(X)*(len(X)-1)//2,
        raw_rtol=1e-10,raw_atol=1e-12,normalized_distance_max=1e-5,flags=flags,
        status='REVIEW_REQUIRED_NO_PACKET' if flags else 'NO_FLAG_AT_FROZEN_TOLERANCES_NOT_PROOF_OF_INDEPENDENCE')


def allowed(task):
    variant=task['source_provenance'].get('dataset_variant')
    if variant in PROFILES and variant not in ('GASOLINE_PLS_60','WHEAT_OHPL_100'):raise Blocked('NEW_PROFILES_REQUIRE_FROZEN_TRAIN_ONLY_ADAPTER')
    if variant=='SYNTHETIC' and task['dataset_id'].startswith('FIXTURE_') and task['exposure']=='SYNTHETIC_TEST_ONLY': return
    if variant not in PROFILES or task['dataset_id']!=variant: raise Blocked('ONLY_DECLARED_EXTERNAL_TASKS_NO_TECATOR')
    p=PROFILES[variant]
    contract=task['source_provenance'].get('import_contract',{})
    if task['target']!=p['target'] or task['unit']!=p['unit']: raise Blocked('TARGET_UNIT_PROFILE_MISMATCH')
    if contract:
        if contract['schema']!='CRAN_IMPORT_V2' or task['group_semantics']!='SAMPLE_LEVEL_CV' or contract['grouping']!='SAMPLE_LEVEL_CV': raise Blocked('SAMPLE_LEVEL_CONTRACT_DRIFT')
        if task['source_provenance'].get('physical_groups_verified') is not False: raise Blocked('UNSUPPORTED_PHYSICAL_GROUP_CLAIM')
        if variant=='WHEAT_OHPL_100' and (task['unit']!='SOURCE_NATIVE_REFERENCE_VALUE' or task['reference_basis']!='SOURCE_NATIVE_REFERENCE_VALUE_BASIS_NOT_CONFIRMED'): raise Blocked('WHEAT_NATIVE_LABEL_REQUIRED_NO_PERCENT_CLAIM')


def prepare(metadata,packet_dir,custodian_dir):
    m=read(metadata); out=safe(packet_dir); ev=safe(custodian_dir)
    if m.get('dataset_variant') in PROFILES and m['dataset_variant'] not in ('GASOLINE_PLS_60','WHEAT_OHPL_100'):raise Blocked('NEW_PROFILES_MUST_NOT_USE_LEGACY_80_20_SPLITTER')
    required={'dataset_variant','dataset_id','target','unit','reference_basis','source','axis','sample_id_column','group_id_column','target_column',
        'spectral_columns','group_semantics','evidence','exposure'}
    imported=m.get('import_contract',{})
    if imported:
        required.add('import_contract')
    if set(m)!=required or set(m['evidence'])!={'rights','target','axis','groups','source_provenance'}: raise Blocked('EXTERNAL_METADATA_SCHEMA')
    if any(not isinstance(m[k],str) or not m[k] or any(word in m[k].upper() for word in ('UNVERIFIED','UNKNOWN','TODO')) for k in ('unit','reference_basis','group_semantics')): raise Blocked('ACTUAL_TARGET_GROUP_METADATA_REQUIRED')
    source=bound(m['source']); axis_path=bound(m['axis'])
    for value in m['evidence'].values(): bound(value)
    conversion=None
    if imported:
        from .cran_import import validate_bundle
        if imported.get('schema')!='CRAN_IMPORT_V2' or imported.get('grouping')!='SAMPLE_LEVEL_CV': raise Blocked('IMPORT_CONTRACT_SCHEMA')
        receipt_path=bound(imported['conversion_receipt'])
        try: conversion=validate_bundle(receipt_path.parent)
        except (ValueError,KeyError) as exc: raise Blocked('CONVERSION_PROVENANCE_OR_VALUES:'+str(exc)) from exc
        d=conversion['variant']; expected_origin='NATIVE_OBJECT' if d=='GASOLINE_PLS_60' else 'DOCUMENTATION'
        if m['dataset_variant']!=d or m['group_semantics']!='SAMPLE_LEVEL_CV' or imported['axis_origin']!=expected_origin or source!=receipt_path.parent/'source.csv' or axis_path!=receipt_path.parent/'axis.csv': raise Blocked('CONVERSION_METADATA_MAPPING')
        if m['unit']!=conversion['unit'] or m['reference_basis']!=conversion['reference_basis'] or m['target']!=conversion['target_field']: raise Blocked('SOURCE_LABEL_UNIT_TRANSFORM_FORBIDDEN')
    if out.exists() or ev.exists() or within(out,ev) or within(ev,out) or any(within(p,out) or within(p,ev) for p in [source,axis_path]+[Path(v['path']) for v in m['evidence'].values()]): raise Blocked('EXCLUSIVE_NONOVERLAPPING_OUTPUTS_REQUIRED')
    with source.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); header=reader.fieldnames; rows=list(reader)
    columns=m['spectral_columns']; special=[m[k] for k in ('sample_id_column','group_id_column','target_column')]
    if not header or len(set(header))!=len(header) or len(set(columns))!=len(columns) or len(set(special))!=3 or set(columns)&set(special) or not set(columns+special)<=set(header): raise Blocked('SOURCE_COLUMN_MAPPING')
    with axis_path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['channel_id','wavelength_nm']: raise Blocked('EXPLICIT_AXIS_SCHEMA')
        coordinates=list(reader)
    if [r['channel_id'] for r in coordinates]!=columns: raise Blocked('AXIS_SPECTRA_ORDER_MISMATCH')
    axis=np.asarray([float(r['wavelength_nm']) for r in coordinates]); X=np.asarray([[float(r[c]) for c in columns] for r in rows]); y=np.asarray([float(r[m['target_column']]) for r in rows])
    ids=tuple(r[m['sample_id_column']] for r in rows); groups=tuple(r[m['group_id_column']] for r in rows)
    data=Data(X,y,ids,groups,axis,tuple(columns),m['target'],m['unit'])
    duplicate_review=None
    if imported:
        if ids!=groups: raise Blocked('SAMPLE_LEVEL_KEYS_MUST_MATCH_IDS_NOT_PHYSICAL_GROUPS')
        duplicate_review=_sample_review(data)
        if duplicate_review['flags']:
            write(out.with_name(out.name+'_duplicate_review.json'),duplicate_review)
            raise Blocked('SUSPECT_DUPLICATE_REQUIRES_REVIEW_NO_REPARTITION_OR_ROW_DELETION')
    data.validate()
    variant=m['dataset_variant']; synthetic=variant=='SYNTHETIC' and m['dataset_id'].startswith('FIXTURE_') and m['exposure']=='SYNTHETIC_TEST_ONLY'
    if not synthetic:
        if variant not in PROFILES or m['dataset_id']!=variant: raise Blocked('EXTERNAL_VARIANT_NOT_DECLARED')
        p=PROFILES[variant]
        if list(X.shape)!=p['shape'] or [float(axis.min()),float(axis.max())]!=p['axis'] or m['target']!=p['target'] or m['unit']!=p['unit']: raise Blocked('ACTUAL_VARIANT_PROFILE_MISMATCH')
        if m['exposure']!='NEW_TASK_LOCKED_FINAL_NOT_USED_FOR_DEVELOPMENT': raise Blocked('EXPOSURE_MUST_BE_DECLARED')
    # Depends on physical group identity, never target values or candidate scores.
    order=sorted(set(groups),key=lambda g:(digest(dict(rule='SCIENCE_EXTERNAL_GROUP80_V1',dataset=m['dataset_id'],seed=20261016,group=g)),g))
    cut=int(.8*len(order))
    if cut<3 or cut>=len(order): raise Blocked('INSUFFICIENT_GROUPS')
    tr=[i for i,g in enumerate(groups) if g in set(order[:cut])]; te=[i for i,g in enumerate(groups) if g in set(order[cut:])]
    if len(tr)<12 or len(te)<2: raise Blocked('INSUFFICIENT_POPULATION')
    # Conservative fixed numerical near-duplicate screen; no target-aware grouping,
    # row deletion or threshold tuning. Actual replicate map must resolve flags.
    centered=X-X.mean(axis=1,keepdims=True); norm=np.linalg.norm(centered,axis=1)
    z=centered/np.maximum(norm[:,None],1e-12)
    for i in tr:
        for j in te:
            if np.linalg.norm(z[i]-z[j])<=1e-10: raise Blocked('CROSS_PARTITION_NUMERICAL_NEAR_DUPLICATE_REQUIRES_SOURCE_GROUP_EVIDENCE')
    out.mkdir(); ev.mkdir()
    np.savez_compressed(out/'train.npz',X=X[tr],y=y[tr],sample_ids=np.asarray(ids)[tr],group_ids=np.asarray(groups)[tr],axis=axis,channel_ids=np.asarray(columns))
    np.savez_compressed(out/'final_features.npz',X=X[te],sample_ids=np.asarray(ids)[te],group_ids=np.asarray(groups)[te],axis=axis,channel_ids=np.asarray(columns))
    labels=ev/'final_labels.csv'
    with labels.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['sample_id','group','y_true']); writer.writeheader()
        for i in te: writer.writerow(dict(sample_id=ids[i],group=groups[i],y_true=float(y[i])))
    snapshot=dict(rule='SCIENCE_EXTERNAL_GROUP80_V1',seed=20261016,train_ids=[ids[i] for i in tr],final_ids=[ids[i] for i in te],
        train_groups=order[:cut],final_groups=order[cut:],inner_by_seed={})
    if imported: snapshot.update(partition_mode='SAMPLE_LEVEL_CV',keys_are_physical_groups=False)
    train=data.subset(snapshot['train_ids'])
    for seed in (42,43,44): snapshot['inner_by_seed'][str(seed)]=group_folds(train.ids,train.groups,seed+1000)
    write(out/'split_snapshot.json',snapshot)
    # Runtime has no path to raw source or custodian labels. Evidence references
    # are retained as SHA only except already-approved rights evidence.
    task=dict(schema='v4_external_task_v1',dataset_id=m['dataset_id'],target=m['target'],unit=m['unit'],reference_basis=m['reference_basis'],
        rights_evidence=m['evidence']['rights'],group_semantics=m['group_semantics'],train=dict(path=str(out/'train.npz'),sha256=sha(out/'train.npz')),
        prediction_features=dict(path=str(out/'final_features.npz'),sha256=sha(out/'final_features.npz')),final_labels_sha256=sha(labels),seeds=[42,43,44],exposure=m['exposure'],
        source_provenance=dict(dataset_variant=variant,metadata_sha256=sha(metadata),source_sha256=sha(source),axis_source_sha256=sha(axis_path),
            evidence_sha256={k:v['sha256'] for k,v in m['evidence'].items()},split_snapshot=dict(path=str(out/'split_snapshot.json'),sha256=sha(out/'split_snapshot.json')),
            dataset_independence='SAMPLE_LEVEL_ONLY;NO_CROSS_INSTRUMENT_OR_BATCH_CLAIM' if imported else 'SOURCE_GROUP_EVIDENCE_REQUIRED;NOT_PROVEN_BY_PACKAGE_DOCUMENTATION'))
    if imported:
        # Only byte identities/semantics enter runtime, not raw all-label paths.
        task['source_provenance'].update(import_contract={k:v for k,v in imported.items() if k!='conversion_receipt'},
            original_file_sha256=conversion['raw_file_sha256'],download_url=conversion['download_url'],package_description=conversion['package_description'],
            axis_origin=conversion['coordinate_origin'],target_original_shape=conversion['target_original_shape'],target_transform='NONE',
            physical_groups_verified=False,label_unit_status='SOURCE_NATIVE_NOT_CONFIRMED' if m['target']=='protein' else 'SOURCE_OCTANE_SCALE')
        write(out/'sample_level_duplicate_review.json',duplicate_review)
    write(out/'task.json',task)
    write(ev/'custodian_receipt.json',dict(task_sha256=sha(out/'task.json'),metadata_sha256=sha(metadata),final_labels_sha256=sha(labels),
        isolation='INSTITUTION_CONTROLS_ACCESS;NO_ACL_CHANGES',original_source_paths=dict(source=m['source'],axis=m['axis']),metadata=m))
    return task


def load_train(task):
    allowed(task); bound(task['rights_evidence'])
    snapshot=read(bound(task['source_provenance']['split_snapshot']))
    with np.load(bound(task['train']),allow_pickle=False) as a:
        if set(a.files)!={'X','y','sample_ids','group_ids','axis','channel_ids'}: raise Blocked('TRAIN_PACKET_SCHEMA')
        data=Data(a['X'].copy(),a['y'].copy(),tuple(a['sample_ids'].tolist()),tuple(a['group_ids'].tolist()),a['axis'].copy(),tuple(a['channel_ids'].tolist()),task['target'],task['unit'],task['exposure']=='SYNTHETIC_TEST_ONLY')
    data.validate()
    if list(data.ids)!=snapshot['train_ids'] or set(data.groups)!=set(snapshot['train_groups']) or set(snapshot['train_ids'])&set(snapshot['final_ids']) or set(snapshot['train_groups'])&set(snapshot['final_groups']): raise Blocked('FROZEN_SPLIT_MEMBERSHIP_DRIFT')
    cells=[]
    for seed in (42,43,44):
        inner=snapshot['inner_by_seed'][str(seed)]
        if inner!=group_folds(data.ids,data.groups,seed+1000): raise Blocked('FROZEN_INNER_MEMBER_OR_ORDER_DRIFT')
        cell=dict(seed=seed,fold=0,train_ids=list(data.ids),validation_ids=[],inner=inner); verify_cell(data,cell); cells.append(cell)
    return data,cells
