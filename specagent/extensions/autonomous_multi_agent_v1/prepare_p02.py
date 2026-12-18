"""Export one pinned development spectrum without reference labels or fitting."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from webapp.corn_applicability import training_spectra,screen
from .shadow_models import inspect_asset,_identity
from webapp.common import ROOT

def prepare(out):
    X,ids=training_spectra();i=ids.index('CORN_P02');q=X[i:i+1];axis=np.arange(1100.,2500.,2.)
    if np.array_equal(q[0],X[ids.index('CORN_P01')]):raise ValueError('P02_NOT_DISTINCT_FROM_P01')
    root=ROOT/'task_input/references';assets={}
    for t in ('moisture','oil','protein','starch'):
        a=inspect_asset(t,root/'SPECAGENT_CORN_FOUR_TARGET_V2_ACCEPTANCE.zip',root/'SPECAGENT_MODEL_ASSET_HANDOFF.zip')
        identity=_identity(q,'CORN_P02',a,X,ids)
        if identity['status']!='TRAINING_SAMPLE_CONFIRMED':raise ValueError('TRAINING_IDENTITY_NOT_CONFIRMED:'+t)
        assets[t]={'model_sha256':a['model_sha256'],'sample_identity':identity['status']}
    ood=screen(q,reference=X)
    if ood['status']!='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS':raise ValueError('TRAINING_REPLAY_OOD_FAIL')
    with Path(out).open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['sample_id']+['nm_'+str(float(a)) for a in axis]);w.writerow(['CORN_P02']+[repr(float(v)) for v in q[0]])
    return {'sample_id':'CORN_P02','scope':'TRAINING_REPLAY_ONLY;DEVELOPMENT_ONLY_NONBLIND','output_sha256':hashlib.sha256(Path(out).read_bytes()).hexdigest().upper(),'models':assets,'ood':ood,'input_representation':'UNKNOWN','unit':'UNKNOWN','labels_parsed':False,'new_fits':0,'new_predict_calls':0}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();print(json.dumps(prepare(a.output),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
