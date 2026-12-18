"""Custodian-only outer packet construction; never run in Agent/search process.

No fitting, deployment loading, split generation, source-ID invention or scoring.
Old V2.2 release consumes query_binding.json; separate scorer alone sees truth.
"""
import argparse
import csv
import gzip
import io
import json
import pickle
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from study_runtime.common import Blocked,safe,read,write,sha,digest,new_output
from study_runtime.dataset_profiles import KNOWN_SOURCES,NEW_PROFILES


class NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if module in ('numpy.core.multiarray','numpy._core.multiarray') and name in ('_reconstruct','scalar'):
            return getattr(np.core.multiarray,name)
        if module=='numpy' and name in ('ndarray','dtype'):return getattr(np,name)
        # Python 2 NumPy pickles encode raw bytes through this exact codec.
        if module=='_codecs' and name=='encode':
            def latin1(value,encoding='latin1',errors='strict'):
                if encoding not in ('latin1','latin-1') or errors!='strict':raise Blocked('PICKLE_CODEC_DENIED')
                return value.encode('latin1')
            return latin1
        raise Blocked('PICKLE_GLOBAL_DENIED')


def melamine_rows(obj,spectral_keys,target_key):
    """Keys must come from actual source structure, never guessed target semantics.

    Concatenation is accepted only when every row hashes to the frozen roster;
    train labels must also match the frozen train packet before output creation.
    """
    recipes=NEW_PROFILES['MELAMINE_TURBIDITY']['recipes']
    if not isinstance(obj,dict) or not set(recipes)<=set(obj) or not spectral_keys or len(set(spectral_keys))!=len(spectral_keys):
        raise Blocked('MELAMINE_STRUCTURE_OR_KEYS')
    for recipe,n in recipes.items():
        item=obj[recipe]
        if not isinstance(item,dict) or any(k not in item for k in list(spectral_keys)+[target_key]):
            raise Blocked('MELAMINE_EXACT_SOURCE_KEYS_REQUIRED')
        arrays=[np.asarray(item[k],dtype=float) for k in spectral_keys]
        if any(a.ndim!=2 or a.shape[0]!=n for a in arrays):raise Blocked('MELAMINE_RECIPE_SAMPLE_COUNT')
        X=np.concatenate(arrays,axis=1);y=np.asarray(item[target_key],dtype=float)
        if X.shape!=(n,346) or y.shape not in ((n,),(n,1)):raise Blocked('MELAMINE_TARGET_OR_CHANNELS')
        y=y.reshape(n)
        if not np.isfinite(X).all() or not np.isfinite(y).all():raise Blocked('MELAMINE_NONFINITE')
        for row,value in zip(X,y):yield dict(X=row,y=float(value),group=recipe,source_id=None)


def ossl_rows(visnir,lab,roster):
    required=set(roster['sample_ids']);labels={}
    with gzip.open(lab,'rt',encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            s=row['id.layer_uuid_txt']
            if row['dataset.code_ascii_txt']!='ICRAF.ISRIC' or s not in required:continue
            value=row['clay.tot_usda.a334_w.pct']
            if value in ('','NA','NaN','nan'):continue
            value=float(value)
            if not np.isfinite(value):raise Blocked('OSSL_NONFINITE_TARGET')
            if s in labels and labels[s]!=value:raise Blocked('OSSL_CONFLICTING_REFERENCE_UUID')
            labels[s]=value
    seen=set()
    with gzip.open(visnir,'rt',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        columns=[h for h in reader.fieldnames if h.startswith('scan_visnir.') and h.endswith('_ref')]
        axis=[float(h[len('scan_visnir.'):].split('_')[0]) for h in columns]
        if axis!=roster['axis'] or len(set(columns))!=len(columns):raise Blocked('OSSL_SOURCE_AXIS_ORDER')
        for row in reader:
            s=row['id.layer_uuid_txt']
            if row['dataset.code_ascii_txt']!='ICRAF.ISRIC' or s not in required or s in seen or s not in labels:continue
            try:X=np.array([float(row[k]) for k in columns],dtype=float)
            except ValueError:continue
            if not np.isfinite(X).all():continue
            seen.add(s)  # Same first-complete-scan rule as frozen PREP_V2.
            yield dict(X=X,y=labels[s],group=s,source_id=s)
    if seen!=required:raise Blocked('OSSL_FROZEN_UUIDS_MISSING')


def match_frozen(rows,roster,snapshot,train):
    ids=roster['sample_ids'];groups=roster['group_ids'];hashes=roster['spectrum_sha256']
    if len(set(ids))!=len(ids) or not(len(ids)==len(groups)==len(hashes)):raise Blocked('ROSTER_IDENTITY')
    keys={}
    for s,g,h in zip(ids,groups,hashes):keys.setdefault((g,h),[]).append(s)
    if any(len(v)!=1 for v in keys.values()):raise Blocked('AMBIGUOUS_SOURCE_IDENTITY_NO_ROW_ORDER_GUESS')
    matched={}
    for row in rows:
        h=digest(row['X'].tolist());candidates=keys.get((row['group'],h),[])
        if len(candidates)!=1:raise Blocked('SOURCE_ROW_NOT_IN_FROZEN_ROSTER')
        s=candidates[0]
        if s in matched or row['source_id'] not in (None,s):raise Blocked('SOURCE_UUID_OR_DUPLICATE_DRIFT')
        matched[s]=row
    if set(matched)!=set(ids):raise Blocked('SOURCE_POPULATION_INCOMPLETE')
    tids=train['sample_ids'].tolist();gids=train['group_ids'].tolist();outer=snapshot['excluded_ids']
    if tids!=snapshot['cell']['train_ids'] or len(set(outer))!=len(outer) or set(tids)&set(outer) or set(tids)|set(outer)!=set(ids):
        raise Blocked('OUTER_TRAIN_MEMBERSHIP')
    gm=dict(zip(ids,groups))
    if any(gm[s]!=g for s,g in zip(tids,gids)) or {gm[s] for s in outer}!=set(snapshot['excluded_groups']) or set(gids)&set(snapshot['excluded_groups']):
        raise Blocked('OUTER_GROUP_LEAKAGE')
    if not np.array_equal(train['axis'],roster['axis']) or train['channel_ids'].tolist()!=roster['channel_ids']:
        raise Blocked('TRAIN_AXIS_IDENTITY')
    if train['X'].shape!=(len(tids),len(roster['axis'])) or train['y'].shape!=(len(tids),):raise Blocked('TRAIN_PACKET_SHAPE')
    for s,x,y in zip(tids,train['X'],train['y']):
        if not np.array_equal(x,matched[s]['X']) or float(y)!=matched[s]['y']:raise Blocked('SOURCE_TARGET_OR_TRAIN_ROW_DRIFT')
    train_hash={digest(row.tolist()) for row in train['X']}
    if any(digest(matched[s]['X'].tolist()) in train_hash for s in outer):raise Blocked('OUTER_EXACT_SPECTRUM_LEAKAGE')
    return outer,np.vstack([matched[s]['X'] for s in outer]),[matched[s]['y'] for s in outer]


def build(config,config_sha,raw_paths,out,spectral_keys=(),target_key=None):
    path=safe(config)
    if sha(path)!=config_sha:raise Blocked('CONFIG_FILE_SHA')
    c=read(path);b=c['train_binding'];task=b['source'];dataset=c['contract']['dataset_id']
    if c['schema']!='CONTROLLED_RUN_CONFIG_V2' or digest({k:v for k,v in c.items() if k!='config_sha'})!=c['config_sha'] or \
            digest(b)!=c['contract']['train_binding_sha'] or b['schema']!='PROFILE_TRAIN_BINDING_V1' or \
            task['exposure']!='DEVELOPMENT_ONLY_FINAL_SEALED' or c['contract']['allow_holdout'] is not False:
        raise Blocked('OLD_CONFIG_IDENTITY_OR_SCOPE')
    if dataset not in ('MELAMINE_TURBIDITY','OSSL_VISNIR_CLAY_ICRAF_V12') or task['dataset_id']!=dataset or task['profile_sha256']!=digest(NEW_PROFILES[dataset]):
        raise Blocked('SUPPORTED_FROZEN_PROFILE_ONLY')
    def bound(v):
        p=safe(v['path'])
        if any('holdout' in k.lower() or k.lower().startswith(('final_','outer_truth')) for k in p.parts):raise Blocked('FORBIDDEN_INPUT_PATH')
        if sha(p)!=v['sha256']:raise Blocked('PROFILE_BINDING_DRIFT')
        return p
    roster=read(bound(task['source_identity']));snap=read(bound(task['split_snapshot']))
    if roster['schema']!='PROFILE_SOURCE_IDENTITY_V1' or snap['schema']!='PROFILE_FROZEN_TRAIN_SPLIT_V1' or \
            roster['dataset_id']!=dataset or snap['dataset_id']!=dataset or snap['cell']!=b['cell'] or \
            snap.get('final_ids') or snap['cell']['validation_ids']:
        raise Blocked('FROZEN_OUTER_SCOPE_OR_SPLIT')
    family='MELAMINE' if dataset=='MELAMINE_TURBIDITY' else 'OSSL'
    expected=KNOWN_SOURCES[family];sources={p.name:safe(p) for p in map(Path,raw_paths)}
    if len(sources)!=len(raw_paths) or set(sources)!=set(expected) or roster['source_sha256']!=expected:raise Blocked('OFFICIAL_SOURCE_SET')
    for name,p in sources.items():
        if any('holdout' in k.lower() or k.lower().startswith('final_') for k in p.parts):raise Blocked('FINAL_INPUT_FORBIDDEN')
        if sha(p)!=expected[name]:raise Blocked('OFFICIAL_SOURCE_SHA')
    if family=='MELAMINE':
        if not target_key:raise Blocked('EXACT_MELAMINE_TARGET_KEY_REQUIRED')
        p=sources['Melamine_Dataset.pkl'];blob=p.read_bytes()
        import hashlib
        if hashlib.sha256(blob).hexdigest().upper()!=expected[p.name]:raise Blocked('SOURCE_CHANGED_DURING_READ')
        obj=NumpyOnlyUnpickler(io.BytesIO(blob),encoding='latin1').load()
        rows=melamine_rows(obj,spectral_keys,target_key)
    else:rows=ossl_rows(sources['ossl_visnir_L0_v1.2.csv.gz'],sources['ossl_soillab_L1_v1.2.csv.gz'],roster)
    with np.load(bound(task['train']),allow_pickle=False) as packet:
        outer,X,y=match_frozen(rows,roster,snap,packet)
    for name,p in sources.items():
        if sha(p)!=expected[name]:raise Blocked('SOURCE_CHANGED_DURING_READ')
    # Validate everything before creating a new independent output. Never write an
    # old Session, model, query, seal or score. Partial output is not auto-reused.
    root=new_output(out);query=root/'query';truth=root/'scorer_only';query.mkdir();truth.mkdir()
    np.savez_compressed(query/'query.npz',X=X,sample_ids=np.array(outer),axis=np.array(roster['axis']),channel_ids=np.array(roster['channel_ids']))
    qb=dict(path=str(query/'query.npz'),sha256=sha(query/'query.npz'),partition='DEVELOPMENT_OUTER',
        sample_ids_sha=digest(outer),axis_sha=digest(roster['axis']),channels_sha=digest(roster['channel_ids']))
    write(query/'query_binding.json',qb)
    write(truth/'truth.json',[dict(sample_id=s,y_true=float(v)) for s,v in zip(outer,y)])
    write(truth/'truth_binding.json',dict(path=str(truth/'truth.json'),sha256=sha(truth/'truth.json'),partition='DEVELOPMENT_OUTER',unit=task['unit']))
    receipt=dict(schema='FROZEN_PROFILE_OUTER_BUILD_V1',old_config_sha256=config_sha,dataset=dataset,
        source_files={name:dict(path=str(p),sha256=expected[name]) for name,p in sources.items()},
        frozen_roster=task['source_identity'],frozen_split=task['split_snapshot'],sample_ids_sha=digest(outer),
        query_binding=qb,excluded_group_ids=snap['excluded_groups'],target=task['target'],unit=task['unit'],
        spectral_keys=list(spectral_keys) if family=='MELAMINE' else 'NATIVE_HEADER_ORDER',target_key=target_key if family=='MELAMINE' else 'clay.tot_usda.a334_w.pct',
        fits=0,predictions=0,LLM_calls=0,final_holdout_reads=0,old_sessions_modified=False,
        warning='CUSTODIAN OUTPUT: scorer_only must not be supplied to Agent or auto_run.')
    write(root/'BUILD_RECEIPT.json',receipt);return dict(output=str(root),query_binding=str(query/'query_binding.json'),status='BUILT_NOT_SCORED',fits=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config');p.add_argument('--config-sha')
    p.add_argument('--raw',action='append',required=True);p.add_argument('--out');p.add_argument('--inspect-melamine',action='store_true')
    p.add_argument('--melamine-spectral-keys',nargs='+');p.add_argument('--melamine-target-key')
    a=p.parse_args()
    if a.inspect_melamine:
        if len(a.raw)!=1:raise Blocked('ONE_OFFICIAL_MELAMINE_SOURCE_REQUIRED')
        path=safe(a.raw[0])
        if any('holdout' in k.lower() or k.lower().startswith('final_') for k in path.parts):raise Blocked('FINAL_INPUT_FORBIDDEN')
        blob=path.read_bytes()
        import hashlib
        if path.name!='Melamine_Dataset.pkl' or hashlib.sha256(blob).hexdigest().upper()!=KNOWN_SOURCES['MELAMINE'][path.name]:raise Blocked('OFFICIAL_SOURCE_SHA')
        obj=NumpyOnlyUnpickler(io.BytesIO(blob),encoding='latin1').load()
        if not isinstance(obj,dict):raise Blocked('MELAMINE_STRUCTURE_OR_KEYS')
        result=dict(schema='SOURCE_STRUCTURE_ONLY_NO_VALUES',sha256=sha(path),
            recipes={str(k):{str(a):dict(type=type(b).__name__,shape=list(b.shape) if isinstance(b,np.ndarray) else None)
                for a,b in v.items()} for k,v in obj.items() if isinstance(v,dict)},fits=0)
    else:
        if not all((a.config,a.config_sha,a.out)):p.error('--config, --config-sha, --out required for build')
        result=build(a.config,a.config_sha,a.raw,a.out,a.melamine_spectral_keys or (),a.melamine_target_key)
    print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
