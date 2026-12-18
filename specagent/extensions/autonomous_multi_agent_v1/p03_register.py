"""Create a separate locally reviewed preview registry from a sealed P03 refit receipt."""
import argparse,json
from pathlib import Path
from .p03_refit import BASE,sha

def register(release,refit_dir,output,expected_refit_sha,reviewer,confirmed=False):
    release=Path(release).resolve();refit_dir=Path(refit_dir).resolve();output=Path(output).resolve()
    if confirmed is not True or not reviewer:raise ValueError('RESEARCH_REVIEW_CONFIRMATION_REQUIRED')
    if release not in refit_dir.parents or release not in output.parents or output.exists():raise ValueError('OUTPUT_OR_ASSET_PATH_INVALID')
    receipt=refit_dir/'P03_REFIT_RESULT.json'
    if sha(receipt)!=expected_refit_sha.upper() or not (refit_dir/'COMPLETE').is_file():raise ValueError('REFIT_RECEIPT_SHA_OR_COMPLETION')
    doc=json.loads(receipt.read_text(encoding='utf-8'));art=doc.get('artifacts',[])
    if doc.get('actual_fit_calls')!=2 or doc.get('old_outer_test_labels_parsed')!=0 or {x['target'] for x in art}!=set(BASE) or len(art)!=2:raise ValueError('REFIT_RECEIPT_INVALID')
    ledger=[json.loads(x) for x in (refit_dir/'fit_ledger.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(ledger)!=4 or sum(x.get('status')=='STARTED' for x in ledger)!=2 or sum(x.get('status')=='COMPLETE' for x in ledger)!=2:raise ValueError('REFIT_LEDGER_INVALID')
    for a in art:
        entries=[x for x in ledger if x.get('target')==a['target']]
        if len(entries)!=2 or [x.get('status') for x in entries]!=['STARTED','COMPLETE'] or any(x.get('phase')!='P03_FINAL_REFIT' or x.get('candidate')!=BASE[a['target']] or x.get('n_train')!=98 for x in entries) or entries[1].get('model_sha256')!=a['model_sha256'] or entries[0].get('training_indices')!=entries[1].get('training_indices') or len(set(entries[0].get('training_indices',[])))!=98:raise ValueError('REFIT_LEDGER_BINDING_MISMATCH:'+a['target'])
    registry=json.loads((release/'research_preview_models.json').read_text(encoding='utf-8'))
    for a in art:
        r=next(x for x in registry['records'] if x['source_dataset']=='CORDOBA_141' and x['target']==a['target'])
        if r['configuration']!=BASE[a['target']] or r['oof_metrics']!=a['oof_metrics']:raise ValueError('REFIT_CONFIGURATION_OR_OOF_MISMATCH')
        for name,pathkey in (('model','path'),('preprocessing','preprocessing_path'),('training_spectra','training_spectra_path')):
            path=(refit_dir/a[pathkey]).resolve()
            if refit_dir not in path.parents or sha(path)!=a[name+'_sha256']:raise ValueError('REFIT_ASSET_MISMATCH:'+name)
            r[name+'_path']=path.relative_to(release).as_posix();r[name+'_sha256']=a[name+'_sha256']
        r.update(refit_result_path=receipt.relative_to(release).as_posix(),refit_result_sha256=expected_refit_sha.upper(),source_v4_sha256='7F6213AD9623B03463C766C48E00932953D05EBA944406F090D2B5D4F2E7A63E',training_sample_hash=a['training_sample_hash'],training_sample_count=98,reviewer=reviewer,independent_validation=False,deployment_status='REVIEWED_RESEARCH_PREVIEW')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as f:json.dump(registry,f,indent=2);f.write('\n')
    return output

def main():
    from webapp.common import ROOT
    p=argparse.ArgumentParser();p.add_argument('--refit-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--expected-refit-sha',required=True);p.add_argument('--reviewer',required=True);p.add_argument('--confirm-research-preview-review',action='store_true');a=p.parse_args()
    register(ROOT,a.refit_dir,a.output,a.expected_refit_sha,a.reviewer,a.confirm_research_preview_review)
if __name__=='__main__':main()
