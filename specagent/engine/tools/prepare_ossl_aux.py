"""Custodian-only train-label import; no row removal/imputation or final labels."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from study_runtime.common import Blocked,safe,sha,read,write,digest,new_output
from study_runtime.dataset_profiles import KNOWN_SOURCES,train_bound


def convert(config,config_sha,lab,fields,out):
    path=safe(config)
    if sha(path)!=config_sha:raise Blocked('CONFIG_SHA')
    c=read(path)
    if digest({k:v for k,v in c.items() if k!='config_sha'})!=c['config_sha'] or c['contract']['dataset_id']!='OSSL_VISNIR_CLAY_ICRAF_V12':raise Blocked('AUX_OSSL_ONLY')
    if len(fields)!=3 or len(set(fields))!=3 or fields[0]!='clay.tot_usda.a334_w.pct' or any(not k.endswith('.pct') for k in fields):raise Blocked('ACTUAL_PERCENT_REFERENCE_FIELDS_REQUIRED')
    lab=safe(lab)
    if any('holdout' in s.lower() or s.lower().startswith('final_') for s in lab.parts):raise Blocked('RESERVED_LABEL_PATH')
    expected=KNOWN_SOURCES['OSSL']['ossl_soillab_L1_v1.2.csv.gz']
    if sha(lab)!=expected:raise Blocked('OFFICIAL_OSSL_LAB_SHA')
    with np.load(train_bound(c['train_binding']['source']['train']),allow_pickle=False) as a:ids=a['sample_ids'].tolist();y=a['y'].copy()
    if ids!=c['train_binding']['cell']['train_ids']:raise Blocked('AUX_TRAIN_IDS')
    wanted=set(ids);values={}
    with gzip.open(lab,'rt',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not set(fields+['id.layer_uuid_txt','dataset.code_ascii_txt'])<=set(reader.fieldnames):raise Blocked('AUX_FIELDS_ABSENT_NO_INVENTION')
        for row in reader:
            s=row['id.layer_uuid_txt']
            if s not in wanted or row['dataset.code_ascii_txt']!='ICRAF.ISRIC':continue
            try:value=[float(row[k]) for k in fields]
            except ValueError:raise Blocked('AUX_MISSING_NO_SUBSETTING')
            if s in values and values[s]!=value:raise Blocked('AUX_CONFLICTING_REFERENCES')
            values[s]=value
    if set(values)!=wanted:raise Blocked('AUX_MISSING_TRAIN_SAMPLES_NO_SUBSETTING')
    Y=np.array([values[s] for s in ids])
    if not np.isfinite(Y).all() or np.any((Y<0)|(Y>100)) or not np.array_equal(Y[:,0],y):raise Blocked('AUX_LABEL_IDENTITY_OR_UNITS')
    if sha(lab)!=expected:raise Blocked('SOURCE_DRIFT')
    root=new_output(out);np.savez_compressed(root/'targets.npz',sample_ids=np.array(ids),targets=Y,target_names=np.array(['clay','silt','sand']))
    m=dict(schema='OSSL_AUX_TRAIN_V1',packet=dict(path=str(root/'targets.npz'),sha256=sha(root/'targets.npz')),
        target_names=['clay','silt','sand'],units=['percent']*3,source_sha256=expected,source_fields=fields,sample_ids_sha=digest(ids))
    write(root/'AUXILIARY.json',m)
    return dict(path=str(root/'AUXILIARY.json'),sha256=sha(root/'AUXILIARY.json'),fits=0,outer_ids_imported=0,
        note='Extra labels must be available to both new arms; no proof of multi-task improvement.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--config-sha',required=True)
    p.add_argument('--lab',required=True);p.add_argument('--fields',nargs=3,required=True);p.add_argument('--out',required=True)
    a=p.parse_args();print(json.dumps(convert(a.config,a.config_sha,a.lab,a.fields,a.out),ensure_ascii=True,indent=2))


if __name__=='__main__':main()
