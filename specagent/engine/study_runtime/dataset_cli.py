"""Dataset profiles, train-only validation, bounded timing; no campaign auto-start."""
import argparse
import json
from .common import read,write,safe,sha,digest
from .dataset_profiles import NEW_PROFILES,prepare_profile_binding,make_task
from .resource_probe import make_probe_plan,run_probe,worker,estimate


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('profiles')
    q=sub.add_parser('task');q.add_argument('--dataset',choices=tuple(NEW_PROFILES),required=True)
    for flag in ('train','split-snapshot','source-identity','rights','source-evidence','reference-basis','out'):q.add_argument('--'+flag,required=True)
    q=sub.add_parser('bind');q.add_argument('--task',required=True);q.add_argument('--seed',required=True,type=int);q.add_argument('--out',required=True)
    q=sub.add_parser('probe-plan');q.add_argument('--task',required=True);q.add_argument('--seed',required=True,type=int);q.add_argument('--out',required=True)
    q.add_argument('--max-case-seconds',type=int,default=180);q.add_argument('--memory-bytes',type=int,default=4294967296);q.add_argument('--nvidia-smi')
    q=sub.add_parser('probe');q.add_argument('--plan',required=True);q.add_argument('--out',required=True)
    q=sub.add_parser('_worker');q.add_argument('--plan',required=True);q.add_argument('--case',type=int,required=True);q.add_argument('--out',required=True)
    q=sub.add_parser('estimate');q.add_argument('--results',nargs='+',required=True);q.add_argument('--cells-per-seed',required=True,type=int)
    q.add_argument('--arms',required=True,type=int);q.add_argument('--cpu-workers',required=True,type=int);q.add_argument('--out',required=True)
    a=p.parse_args()
    if a.command=='profiles':value={k:dict(profile=v,profile_sha256=digest(v)) for k,v in NEW_PROFILES.items()}
    elif a.command=='task':
        value=make_task(a.dataset,a.train,a.split_snapshot,a.source_identity,a.rights,a.source_evidence,a.reference_basis)
        # Only construct a task after the existing frozen cell actually validates.
        seed=read(safe(a.split_snapshot))['cell']['seed'];prepare_profile_binding(value,seed)
        write(safe(a.out),value)
    elif a.command=='bind':
        value=prepare_profile_binding(read(safe(a.task)),a.seed);write(safe(a.out),value)
    elif a.command=='probe-plan':
        gpu=dict(path=str(safe(a.nvidia_smi)),sha256=sha(safe(a.nvidia_smi))) if a.nvidia_smi else None
        value=make_probe_plan(a.task,a.seed,a.max_case_seconds,a.memory_bytes,gpu);write(safe(a.out),value)
    elif a.command=='probe':value=run_probe(a.plan,a.out)
    elif a.command=='_worker':value=worker(a.plan,a.case,a.out)
    else:
        value=estimate([read(safe(v)) for v in a.results],a.cells_per_seed,a.arms,a.cpu_workers);write(safe(a.out),value)
    print(json.dumps(value,ensure_ascii=True,allow_nan=False,indent=2))


if __name__=='__main__':main()
