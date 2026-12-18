"""Train-only Corn intake. No row-order entity inference or implicit label columns."""
import csv,io,uuid
import numpy as np
from .common import STORE,read,write,sha,blobsha,digest,key,boot_engine
from .intake import parse,load_dataset,training

TARGETS=('moisture','oil','protein','starch')
ALIASES={'moisture':('moisture','水分'),'oil':('oil','油脂'),'protein':('protein','蛋白质'),'starch':('starch','淀粉')}
ORIGINS=('INSTRUMENT_NATIVE','DOCUMENTED_REFERENCE','UNKNOWN')


def save_corn(raw,mapping,root=STORE):
    allowed={'owner','id','physical_id','instrument','instrument_column','entity_evidence','axis_unit','axis_origin','axis_evidence','features','axis','targets','delimiter','sheet','inner_binding','representation'}
    if type(mapping) is not dict or set(mapping)-allowed:raise ValueError('CORN_MAPPING_KEYS')
    representation=mapping.get('representation','UNKNOWN')
    if representation not in ('UNKNOWN','AS_STORED','ABSORBANCE','REFLECTANCE'):raise ValueError('CORN_REPRESENTATION_DECLARATION_INVALID')
    for k in ('axis_evidence','entity_evidence'):
        if mapping.get(k) is not None and (not isinstance(mapping[k],str) or len(mapping[k].encode('utf-16-le'))//2>500):raise ValueError('CORN_PROVENANCE_TEXT_MAX_500_UTF16')
    if mapping.get('axis_origin') not in ORIGINS:raise ValueError('CORN_AXIS_ORIGIN_REQUIRED')
    if mapping['axis_origin']=='INSTRUMENT_NATIVE' and not mapping.get('axis_evidence'):raise ValueError('NATIVE_AXIS_EVIDENCE_REQUIRED')
    if len(raw)>32*1024*1024:raise ValueError('UPLOAD_TOO_LARGE')
    conversion=None;content=raw
    if raw.startswith(b'PK'):
        from .xlsx_input import to_csv
        content,conversion=to_csv(raw,mapping.get('sheet'))
    delimiter=',' if conversion else mapping.get('delimiter',',')
    if delimiter not in (',','\t'):raise ValueError('CSV_OR_TSV_ONLY')
    rows=list(csv.reader(io.StringIO(content.decode('utf-8-sig')),delimiter=delimiter))
    if len(rows)<2:raise ValueError('EMPTY_DATA')
    header=rows[0]
    if len(set(header))!=len(header) or any(len(r)!=len(header) for r in rows[1:]):raise ValueError('CORN_RECTANGULAR_COLUMNS')
    by_lower={h.casefold():h for h in header}
    if len(by_lower)!=len(header):raise ValueError('CASE_INSENSITIVE_COLUMN_COLLISION')
    targets=mapping.get('targets')
    if targets is None:
        if any(sum(a in by_lower for a in ALIASES[t])>1 for t in TARGETS):raise ValueError('AMBIGUOUS_REFERENCE_ALIAS_REQUIRE_EXPLICIT_MAPPING')
        targets={t:next((by_lower[a] for a in ALIASES[t] if a in by_lower),None) for t in TARGETS}
    if type(targets) is not dict or set(targets)-set(TARGETS):raise ValueError('CORN_TARGET_NAMES')
    targets={t:v for t,v in targets.items() if v is not None}
    if len(set(targets.values()))!=len(targets) or any(v not in header for v in targets.values()):raise ValueError('CORN_TARGET_COLUMNS')
    idcol=mapping.get('id') or by_lower.get('sample_id')
    groupcol=mapping.get('physical_id') or by_lower.get('physical_id')
    icol=mapping.get('instrument_column') or by_lower.get('instrument')
    instrument=mapping.get('instrument','UNKNOWN')
    reserved=set(targets.values())|{v for v in (idcol,groupcol,icol) if v}
    features=mapping.get('features')
    if features is None:
        features=[]
        for h in header:
            if h in reserved:continue
            try:float(h[3:] if h.startswith('nm_') else h)
            except ValueError:continue
            features.append(h)
    if set(features)&reserved:raise ValueError('TARGET_OR_ID_CANNOT_BE_SPECTRAL_FEATURE')
    if icol:
        instruments=[r[header.index(icol)].upper() for r in rows[1:]]
    else:instruments=[str(instrument).upper()]*len(rows[1:])
    if any(i not in ('M5','MP5','MP6','USER_CORN','FOSS_NIRSYSTEM5000') for i in instruments):raise ValueError('CORN_INSTRUMENT_DECLARATION')
    axis_unit=mapping.get('axis_unit','UNKNOWN')
    # A unit in every channel header identifies the stated axis unit, not the instrument.
    unit_from_header=(str(axis_unit).upper()=='UNKNOWN' and mapping.get('axis') is None and bool(features) and all(h.startswith('nm_') for h in features))
    if unit_from_header:axis_unit='nm'
    standard=dict(owner=mapping.get('owner'),id=idcol,group=groupcol,target=next(iter(targets.values()),None),
        target_unit='SOURCE_NATIVE_REFERENCE_VALUE',axis_unit=axis_unit,features=features,delimiter=delimiter)
    if mapping.get('axis') is not None:standard['axis']=mapping['axis']
    data,qc=parse(content,standard)
    if len(data['X'])>240:raise ValueError('CORN_MVP_MAX_240_OBSERVATIONS_NO_SUBSAMPLING')
    values={}
    for t,col in targets.items():
        try:y=np.asarray([float(r[header.index(col)]) for r in rows[1:]],float)
        except ValueError:raise ValueError('CORN_REFERENCE_MUST_BE_FINITE_NUMERIC')
        if not np.isfinite(y).all():raise ValueError('CORN_REFERENCE_MUST_BE_FINITE_NUMERIC')
        values[t]=y
    if data['y'] is not None and float(np.std(data['y']))==0 and any(float(y.std())>0 for y in values.values()):
        variable=next(t for t,y in values.items() if float(y.std())>0)
        standard['target']=targets[variable];data,qc=parse(content,standard)
    if len(set(instruments))>1:
        qc.update(ready_for_research=False,reason='CROSS_INSTRUMENT_PHYSICAL_MAPPING_REQUIRED')
    for t,y in values.items():
        seen={}
        for g,v in zip(data['groups'],y):
            if g in seen and seen[g]!=float(v):raise ValueError('SAME_PHYSICAL_SAMPLE_REFERENCE_DISAGREEMENT')
            seen[g]=float(v)
    qc['conversion']=conversion
    unit=str(qc['axis_unit']).strip().lower()
    # Only the independently audited exact upload binds channel order to MAT axis.
    from .corn_axis import verified
    axis_binding=verified(raw,data['axis'],data['features'],instruments,unit)
    band_eligible=axis_binding is not None and unit=='nm' and len(set(instruments))==1
    corn=dict(schema='CORN_DEVELOPMENT_DATA_V1',targets={t:dict(column=c,unit='SOURCE_NATIVE_REFERENCE_VALUE',reference_basis='UNKNOWN',n=len(data['X']),sd=float(values[t].std())) for t,c in targets.items()},
        instruments=sorted(set(instruments)),representation_declared=representation,axis_unit_evidence='EXPLICIT_NM_COLUMN_PREFIX_NOT_INSTRUMENT_ATTESTATION' if unit_from_header else 'USER_DECLARED_OR_UNKNOWN',physical_mapping='USER_SUPPLIED_KEYS_WITH_SOURCE' if groupcol and mapping.get('entity_evidence') else 'SINGLE_INSTRUMENT_SAMPLE_KEYS_ONLY_NO_TRANSFER_CLAIM',
        entity_evidence=mapping.get('entity_evidence'),axis_origin=mapping['axis_origin'],axis_evidence=mapping.get('axis_evidence'),
        band_ablation_eligible=band_eligible,verified_axis_binding=axis_binding,axis_evidence_verification='DECLARED_BY_DATA_PREPARER_NOT_PROVIDER_ATTESTATION',
        source_scope='USER_CONFIRMED_DEVELOPMENT_ONLY',native_label_units_verified=False)
    uid='ds_'+uuid.uuid4().hex;p=root/'datasets'/uid;p.mkdir(parents=True)
    (p/'source.csv').write_bytes(raw)
    np.savez_compressed(p/'train.npz',X=data['X'],y=data['y'] if data['y'] is not None else np.array([]),
        sample_ids=np.array(data['ids']),group_ids=np.array(data['groups']),axis=data['axis'],channel_ids=np.array(data['features']))
    np.savez_compressed(p/'corn_targets.npz',**values)
    if mapping.get('inner_binding') is not None:
        binding=mapping['inner_binding']
        if type(binding) is not dict or set(binding)!={'schema','seed','fold','inner','source_config_sha256'} or binding['schema']!='CORN_APPROVED_INNER_MEMBERS_V1' or binding['seed'] not in (42,43,44) or type(binding['fold']) is not int or binding['fold']<0 or not isinstance(binding['source_config_sha256'],str) or not __import__('re').fullmatch('[A-Fa-f0-9]{64}',binding['source_config_sha256']):raise ValueError('CORN_APPROVED_INNER_BINDING_SCHEMA')
        if type(binding['inner']) is not list or len(binding['inner'])!=3 or any(type(f) is not dict or set(f)!={'train_ids','validation_ids'} for f in binding['inner']):raise ValueError('CORN_INNER_MEMBERS_ONLY_NO_TRUTH_FIELDS')
        if data['y'] is None:raise ValueError('FROZEN_SUPERVISED_BINDING_NEEDS_REFERENCE')
        boot_engine()
        from specagent_v4.data import Data,verify_cell
        from study_runtime.train_view import view_identity
        d=Data(data['X'],data['y'],tuple(data['ids']),tuple(data['groups']),data['axis'],tuple(data['features']),standard['target'],'SOURCE_NATIVE_REFERENCE_VALUE',False)
        cell=dict(seed=binding['seed'],fold=binding['fold'],train_ids=list(d.ids),validation_ids=[],inner=binding['inner'])
        d.validate();verify_cell(d,cell)
        write(p/'NATIVE_INNER_BINDING.json',dict(schema='APPROVED_TRAIN_INNER_ONLY_V1',cell=cell,dataset_values_sha=view_identity(d,cell)['dataset_values_sha'],source_config_sha256=binding['source_config_sha256']))
        corn['native_inner_binding_sha256']=sha(p/'NATIVE_INNER_BINDING.json')
        corn['split_source']='SUPPLIED_FROZEN_MEMBERSHIP;SOURCE_HASH_DECLARED_BY_PREPARER;NO_REPARTITION'
    corn['targets_sha256']=sha(p/'corn_targets.npz');write(p/'CORN.json',corn)
    meta=dict(dataset_id=uid,source_sha256=blobsha(raw),packet_sha256=sha(p/'train.npz'),mapping=standard,diagnostic=qc,
        corn=corn,corn_sidecar_sha256=sha(p/'CORN.json'))
    write(p/'DATASET.json',meta);return meta


def load_corn(uid,root=STORE):
    a,m=load_dataset(uid,root);p=root/'datasets'/key(uid)
    if 'corn_sidecar_sha256' not in m or sha(p/'CORN.json')!=m['corn_sidecar_sha256']:raise ValueError('CORN_SIDECAR_DRIFT')
    c=read(p/'CORN.json')
    if c!=m['corn'] or sha(p/'corn_targets.npz')!=c['targets_sha256']:raise ValueError('CORN_TARGET_IDENTITY_DRIFT')
    if c.get('native_inner_binding_sha256') and sha(p/'NATIVE_INNER_BINDING.json')!=c['native_inner_binding_sha256']:raise ValueError('CORN_FROZEN_INNER_BINDING_DRIFT')
    with np.load(p/'corn_targets.npz',allow_pickle=False) as z:ys={t:z[t].copy() for t in z.files}
    if set(ys)!=set(c['targets']) or any(v.shape!=(len(a['X']),) or not np.isfinite(v).all() for v in ys.values()):raise ValueError('CORN_TARGET_SHAPE')
    return a,ys,m


def target_view(uid,target,seed,root=STORE):
    a,ys,meta=load_corn(uid,root)
    if target not in ys or float(np.std(ys[target]))<=0:raise ValueError('TARGET_UNAVAILABLE_OR_CONSTANT_NO_FIT')
    data,cell,_=training(uid,seed,root)
    from specagent_v4.data import Data,verify_cell
    view=Data(data.X,ys[target],data.ids,data.groups,data.axis,data.channels,target,'SOURCE_NATIVE_REFERENCE_VALUE',False,data.axis_segments)
    view.validate();verify_cell(view,cell)
    return view,cell,meta


def audit_summary(uid,root=STORE):
    a,ys,m=load_corn(uid,root)
    return dict(diagnostic=m['diagnostic'],corn=m['corn'],source_sha256=m['source_sha256'],
        packet_sha256=m['packet_sha256'],sample_ids_sha256=digest(a['sample_ids'].tolist()),groups_sha256=digest(a['group_ids'].tolist()),
        axis_sha256=digest(a['axis'].tolist()),targets_available=list(ys),
        supervised_metrics='UNMEASURED_UNTIL_REAL_INNER_FITS',chemical_identity='NOT_ESTABLISHED_BY_SPECTRAL_SIMILARITY')
