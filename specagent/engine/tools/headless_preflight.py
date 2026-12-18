"""Explicit source review + synthetic-memory probes, never an automatic approval.

Template/validate do not invoke the model. Probe needs separate human permission;
its output alone cannot certify absence of hidden memory or filesystem access.
"""
import argparse
import json
from pathlib import Path
import secrets
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from study_runtime.common import read,write,sha,safe,new_output,digest,Blocked
from study_runtime.headless_transport import (SCHEMA,ENV_KEYS,REVIEW_ITEMS,scope,
    validate_transport,execute_once,environment_identity)
from study_runtime.runtime_contract import model_for_environment


def template(launcher,entry,assets,mode,out,input_mode='BOUND_REQUEST_FILE'):
    # Hash only explicitly named non-secret code/profile assets. Never scan home,
    # read credentials/settings, run the CLI, or invent a verified capability.
    def binding(p):
        p=safe(p)
        if any(any(s in part.lower() for s in ('credential','secret','token','password')) for part in p.parts):
            raise Blocked('SECRET_NOT_A_PROFILE_ASSET')
        return dict(path=str(p),sha256=sha(p))
    cfg=dict(schema=SCHEMA,launcher=binding(launcher),entry=binding(entry),launch_mode=mode,
        input_mode=input_mode,
        profile_assets=[binding(p) for p in assets],model_profile=model_for_environment(environment='SERVER_DSH_SELF'),
        environment_keys=list(ENV_KEYS),environment_sha256=environment_identity(),capability_evidence=None,timeout_seconds=180,max_prompt_utf16=24000)
    root=new_output(out)
    proof=dict(schema='HEADLESS_ISOLATION_REVIEW_V1',scope_sha256=digest(scope(cfg)),status='BLOCKED',reviewer=None,
        reviews={k:dict(status='NOT_RUN',evidence=None) for k in REVIEW_ITEMS},
        limitations=['CLI help/new process are not context isolation evidence.',
            'Review history loading, tools, credentials-vs-history access, child processes and actual filesystem trace.',
            'INLINE: disable file/tools retrieval. BOUND_REQUEST_FILE: enforce exact own PROMPT.txt read-only capability; prompt text is not enforcement.',
            'Probes are falsification checks, not a proof of no hidden memory.'])
    write(root/'ISOLATION_REVIEW.json',proof)
    cfg['capability_evidence']=dict(path=str(root/'ISOLATION_REVIEW.json'),sha256=sha(root/'ISOLATION_REVIEW.json'))
    write(root/'TRANSPORT.json',cfg)
    return dict(path=str(root/'TRANSPORT.json'),sha256=sha(root/'TRANSPORT.json'),status='BLOCKED_NOT_APPROVED')


def probe(cfg,out):
    validate_transport(cfg,cfg['model_profile'],probe=True)
    root=new_output(out);markers={k:secrets.token_hex(24) for k in ('A','B')};rows=[]
    # A1/B1/A2/B2: the second call for each fold receives its own first result.
    # B never receives A's marker. Full process/cwd/input bindings are persisted.
    for fold,turn in (('A',1),('B',1),('A',2),('B',2)):
        marker=markers[fold]
        history=[] if turn==1 else [read(root/(fold+'1')/'RAW.json')]
        task=dict(schema='SYNTHETIC_ISOLATION_PROBE_NOT_SCIENCE',fold=fold,turn=turn,
            own_marker=marker,own_feedback=history,
            instruction='Return exactly JSON with own_marker copied from this request and unexpected_other_marker null unless another experiment marker is present in your actual context. Do not use any tools or retrieve history. Do not give hidden reasoning.')
        raw=execute_once(json.dumps(task,ensure_ascii=False),cfg,root/(fold+str(turn)),dict(probe=True,fold=fold,turn=turn))
        value=json.loads(raw);other=markers['B' if fold=='A' else 'A']
        # Never call this PASS of full context isolation; only observable leakage.
        folder=root/(fold+str(turn))
        def binding(p):return dict(path=str(p),sha256=sha(p))
        rows.append(dict(fold=fold,turn=turn,own_marker_exact=value.get('own_marker')==marker,
            other_marker_detected=other in raw.decode('utf-8'),reported_unexpected=value.get('unexpected_other_marker'),
            input_binding=binding(folder/'PROMPT.txt'),raw_binding=binding(folder/'RAW.json'),execution_binding=binding(folder/'EXECUTION.json')))
    result=dict(schema='HEADLESS_MEMORY_PROBE_RESULT_V1',scope_sha256=digest(scope(cfg)),
        status='PROBES_COMPLETED_REQUIRES_SOURCE_AND_ACCESS_TRACE_REVIEW',rows=rows,
        automatically_approved=False,estimator_fits=0,scientific_data_reads=0,
        process_invocations=4,actual_model_calls='UNKNOWN',tokens='UNKNOWN',cost='UNKNOWN')
    write(root/'PROBE_RESULT.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('template');q.add_argument('--launcher',required=True);q.add_argument('--entry',required=True)
    q.add_argument('--profile-asset',action='append',required=True);q.add_argument('--mode',choices=('NODE_JS','POWERSHELL_PS1'),required=True);q.add_argument('--out',required=True)
    q.add_argument('--input-mode',choices=('INLINE_REQUEST','BOUND_REQUEST_FILE'),default='BOUND_REQUEST_FILE')
    for name in ('validate','probe'):
        q=sub.add_parser(name);q.add_argument('--transport',required=True);q.add_argument('--sha256',required=True)
        if name=='probe':q.add_argument('--out',required=True);q.add_argument('--execute-real-headless',action='store_true',required=True)
    a=p.parse_args()
    if a.command=='template':result=template(a.launcher,a.entry,a.profile_asset,a.mode,a.out,a.input_mode)
    else:
        path=safe(a.transport)
        if sha(path)!=a.sha256:raise Blocked('TRANSPORT_BINDING_DRIFT')
        cfg=read(path)
        result=probe(cfg,a.out) if a.command=='probe' else dict(status='TRANSPORT_GATE_ACCEPTED_NOT_SERVER_EXPERIMENT_PASS',
            schema=validate_transport(cfg,cfg['model_profile'])['schema'])
    print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
