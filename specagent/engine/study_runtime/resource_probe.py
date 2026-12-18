"""Small, separately costed CPU probes. Never starts a campaign or changes samples."""
import os
import sys
import time
import platform
import ctypes
import subprocess
from .common import Blocked,digest,read,write,sha,safe,ROOT,metrics
from .train_view import prepare_live_binding
from .controlled_domain import ControlledDomain,MODELS_V2
from specagent_v4.engine import Budget
from specagent_v4.space import controls


def feasibility(data,cell):
    n=[len(f['train_ids']) for f in cell['inner']]
    largest=max(n);full=len(data.ids)
    # A single dense float64 kernel is a lower bound, NOT peak memory.
    return dict(inner_training_rows=n,final_training_rows=full,channels=len(data.axis),
        one_dense_inner_kernel_bytes=8*largest*largest,one_dense_final_kernel_bytes=8*full*full,
        conservative_working_memory_estimate_bytes=8*max(largest,full)**2*6+8*full*len(data.axis)*4,
        estimate_not_measurement=True,GPR_inner_allowed=all(v<=1000 for v in n),GPR_final_allowed=full<=1000,
        full_original_catalogue_ready=full<=1000,
        blocker=None if full<=1000 else 'GPR_TRAIN_SIZE_NO_SUBSAMPLING',
        kernel_cost='KRR/GPR dense O(n^2) memory and O(n^3) solve; SVR convergence/data dependent',
        GPU_execution='NOT_USED_BY_CURRENT_SKLEARN_MODELS',subsampling=False)


def process_memory():
    if os.name=='nt':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
                ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
                 'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        c=Counters();c.cb=ctypes.sizeof(c)
        get=ctypes.windll.kernel32.GetCurrentProcess;get.restype=wintypes.HANDLE
        measure=ctypes.windll.psapi.GetProcessMemoryInfo
        measure.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD];measure.restype=wintypes.BOOL
        if not measure(get(),ctypes.byref(c),c.cb):return dict(status='UNKNOWN')
        return dict(status='MEASURED_PROCESS_PEAK_SINCE_WORKER_START',peak_rss_bytes=int(c.PeakWorkingSetSize),rss_bytes=int(c.WorkingSetSize))
    import resource
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(status='MEASURED_PROCESS_PEAK_SINCE_WORKER_START',peak_rss_bytes=int(peak*(1 if sys.platform=='darwin' else 1024)))


def gpu_sample(binding):
    if binding is None:return dict(status='NOT_MEASURED_NO_APPROVED_NVIDIA_SMI',attributable_GPU_time='UNKNOWN')
    from .dataset_profiles import train_bound
    exe=train_bound(binding)
    if exe.name.lower() not in ('nvidia-smi.exe','nvidia-smi'):raise Blocked('NOT_NVIDIA_SMI')
    try:
        a=subprocess.run([str(exe),'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],
            capture_output=True,text=True,timeout=10,check=True)
        b=subprocess.run([str(exe),'--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],
            capture_output=True,text=True,timeout=10,check=True)
        own=[line for line in a.stdout.splitlines() if line.split(',')[0].strip()==str(os.getpid())]
        return dict(status='MEASURED_SNAPSHOT_NOT_FULL_INTERVAL',worker_pid=os.getpid(),worker_compute_rows=own,
            device_rows=b.stdout.splitlines(),device_rows_include_other_users=True,
            absence_of_PID_not_proof_of_zero_GPU_use=True,attributable_GPU_time='UNKNOWN')
    except (OSError,subprocess.SubprocessError) as exc:
        return dict(status='UNKNOWN_QUERY_FAILED',reason=type(exc).__name__,attributable_GPU_time='UNKNOWN')


def representative(domain,model):
    import numpy as np
    # Declared score-independent midpoint, not the historical champion.
    return domain.decode(np.full(12,.5),model=model,family='SG0',feature='NONE')


def worker(plan_path,index,root):
    import numpy as np
    from threadpoolctl import threadpool_limits
    from .baselines import fit_registered
    from .dataset_profiles import train_bound
    plan=read(safe(plan_path));verify_probe_plan(plan)
    from .common import within
    root=safe(root)
    if type(index) is not int or not 0<=index<4 or not within(root,ROOT/'runs'):
        raise Blocked('PROBE_WORKER_CASE_OR_OUTPUT_BOUNDARY')
    task=read(train_bound(plan['task']));binding,data,cell=prepare_live_binding(task,plan['seed'],return_data=True)
    if digest(binding)!=plan['train_binding_sha256']:raise Blocked('PROBE_DATA_OR_SPLIT_DRIFT')
    c=plan['cases'][index];fold=cell['inner'][0];root=safe(root)
    domain=ControlledDomain(len(data.axis),min(len(f['train_ids']) for f in cell['inner']))
    if plan['cases']!=[representative(domain,m) for m in MODELS_V2]:raise Blocked('PROBE_CANDIDATE_OR_PARAMETER_DRIFT')
    if not root.is_dir() or (root/'RESULT.json').exists() or (root/'STARTED.json').exists():raise Blocked('PROBE_RESTART_FORBIDDEN')
    write(root/'STARTED.json',dict(case=c,scope='FULL_INNER_TRAIN_FOLD_0_ONLY',train_ids_sha256=digest(fold['train_ids']),
        validation_ids_sha256=digest(fold['validation_ids']),estimator_fits_observed=0))
    limits=controls();limits['max_cell_seconds']=plan['max_case_seconds'];limits['max_output_bytes']=plan['max_output_bytes']
    budget=Budget(root,1,limits)
    common=dict(candidate=c,train_binding_sha256=digest(binding),inner_fold=0,subsampling=False,
        execution='CPU_SKLEARN_OR_PLSR',environment=dict(python=sys.version,executable=sys.executable,
        executable_sha256=sha(sys.executable),platform=platform.platform(),numpy=np.__version__),
        gpu_before=gpu_sample(plan['nvidia_smi']),memory_before=process_memory())
    cpu=time.process_time();wall=time.monotonic();model=None
    try:
        if c['model']=='GPR' and len(fold['train_ids'])>1000:raise Blocked('GPR_TRAIN_SIZE_NO_SUBSAMPLING')
        if feasibility(data,cell)['conservative_working_memory_estimate_bytes']>plan['max_estimated_memory_bytes']:
            raise Blocked('PROBE_MEMORY_ESTIMATE_EXCEEDS_APPROVED_LIMIT')
        with threadpool_limits(limits=1):
            identity=c['candidate_id']+':probe_inner0'
            if c['model']=='PLSR':model=fit_registered(budget,c,data,fold['train_ids'],identity,'INNER',200000)
            else:model=budget.fit(c,data,fold['train_ids'],identity,phase='INNER',svr_max_iter=200000)
            positions={s:i for i,s in enumerate(data.ids)};ix=[positions[s] for s in fold['validation_ids']]
            pred=model.predict(data.X[ix]);m=metrics(data.y[ix],pred)
        write(root/'predictions.json',[dict(sample_id=s,y_true=float(y),y_pred=float(p)) for s,y,p in zip(fold['validation_ids'],data.y[ix],pred)])
        common.update(status='COMPLETE',metrics=m,model_metadata=model.metadata())
    except Exception as exc:
        common.update(status='FAILED',reason=str(exc),exception=type(exc).__name__)
    finally:
        common.update(cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,memory_after=process_memory(),
            gpu_after=gpu_sample(plan['nvidia_smi']),estimator_fits_observed=budget.model_invocations,
            fit_attempts=len(budget.fits),fit_ledger=budget.fits,final_refit_attempts=0,LLM_calls=0,
            final_holdout_reads=0,no_campaign_created=True)
        write(root/'RESULT.json',common)
    return common


def verify_probe_plan(p):
    from .checkpoint import source_identity
    from .dataset_profiles import train_bound
    if p.get('schema')!='DATASET_LIGHTWEIGHT_PROBE_V1' or digest({k:v for k,v in p.items() if k!='plan_sha256'})!=p.get('plan_sha256'):
        raise Blocked('PROBE_PLAN_SHA')
    if p['source_identity']!=source_identity() or p['reuse_manifest_sha256']!=sha(ROOT/'REUSE_MANIFEST.json'):
        raise Blocked('PROBE_SOURCE_DRIFT')
    if not 1<=len(p['cases'])<=4 or [c['model'] for c in p['cases']]!=list(MODELS_V2):raise Blocked('PROBE_FOUR_DECLARED_MODELS')
    if not 1<=p['max_case_seconds']<=600 or p['max_estimated_memory_bytes']<=0 or p['max_output_bytes']!=4294967296:
        raise Blocked('PROBE_RESOURCE_LIMITS')
    if p['interpreter']!={'path':str(safe(sys.executable)),'sha256':sha(sys.executable)}:raise Blocked('PROBE_INTERPRETER_DRIFT')
    train_bound(p['task'])
    if p['nvidia_smi']:train_bound(p['nvidia_smi'])


def make_probe_plan(task_path,seed,max_case_seconds=180,max_estimated_memory_bytes=4294967296,nvidia_smi=None):
    from .checkpoint import source_identity
    task_path=safe(task_path);task=read(task_path)
    b,data,cell=prepare_live_binding(task,seed,return_data=True)
    d=ControlledDomain(len(data.axis),min(len(f['train_ids']) for f in cell['inner']))
    p=dict(schema='DATASET_LIGHTWEIGHT_PROBE_V1',task=dict(path=str(task_path),sha256=sha(task_path)),seed=seed,
        train_binding_sha256=digest(b),source_identity=source_identity(),reuse_manifest_sha256=sha(ROOT/'REUSE_MANIFEST.json'),
        interpreter=dict(path=str(safe(sys.executable)),sha256=sha(sys.executable)),cases=[representative(d,m) for m in MODELS_V2],
        max_case_seconds=max_case_seconds,max_estimated_memory_bytes=max_estimated_memory_bytes,max_output_bytes=4294967296,
        nvidia_smi=nvidia_smi,feasibility=feasibility(data,cell),scope='SEPARATE_COSTED_PROBE_NOT_K24_CAMPAIGN')
    p['plan_sha256']=digest(p);verify_probe_plan(p);return p


def run_probe(plan_path,out):
    from .common import new_output
    plan_path=safe(plan_path);p=read(plan_path);verify_probe_plan(p);root=new_output(out)
    results=[]
    for i,c in enumerate(p['cases']):
        case=root/('case_%02d'%i);case.mkdir()
        command=[sys.executable,'-B','-s','-m','study_runtime.dataset_cli','_worker','--plan',str(plan_path),'--case',str(i),'--out',str(case)]
        write(case/'COMMAND.json',dict(argv=command,plan_sha256=p['plan_sha256']))
        try:
            proc=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=p['max_case_seconds']+30)
            with (case/'STDOUT.txt').open('x',encoding='utf-8') as f:f.write(proc.stdout)
            with (case/'STDERR.txt').open('x',encoding='utf-8') as f:f.write(proc.stderr)
            result=read(case/'RESULT.json') if (case/'RESULT.json').exists() else dict(status='BLOCKED_WORKER',exit_code=proc.returncode,estimator_fits_observed='UNKNOWN')
        except subprocess.TimeoutExpired as exc:
            # subprocess.run kills and waits for this worker. No retry or budget refund.
            for name,value in (('STDOUT.txt',exc.stdout),('STDERR.txt',exc.stderr)):
                if isinstance(value,bytes):value=value.decode('utf-8',errors='replace')
                with (case/name).open('x',encoding='utf-8') as f:f.write(value or '')
            observed=0
            if (case/'fit_ledger.jsonl').exists():
                import json
                observed=sum(json.loads(line).get('event')=='ESTIMATOR_INVOKED' for line in (case/'fit_ledger.jsonl').read_text(encoding='utf-8').splitlines())
            result=dict(status='TIMEOUT_UNKNOWN_COMPLETION_NO_RETRY',candidate=c,estimator_fits_observed=observed,wall_seconds_lower_bound=p['max_case_seconds'],metrics=None)
            write(case/'TIMEOUT.json',result)
        results.append(result)
    summary=dict(schema='DATASET_LIGHTWEIGHT_PROBE_RESULTS_V1',plan_sha256=p['plan_sha256'],cases=results,
        dataset_id=read(p['task']['path'])['dataset_id'],seed=p['seed'],full_catalogue_ready=p['feasibility']['full_original_catalogue_ready'],
        campaign='NOT_RUN',LLM_calls=0,final_holdout_reads=0,
        GPU_scaling='NO_ACCELERATION_CLAIM: all probed estimators execute on CPU; 2/3/4 RTX4090 do not accelerate these fits',
        timing_estimates='Use estimate CLI with actual completed probes and explicit task/arm counts; failures block full-catalogue ETA.')
    write(root/'PROBE_RESULTS.json',summary);return summary


def estimate(results,cells_per_seed,arms,cpu_workers):
    if min(cells_per_seed,arms,cpu_workers)<1:raise Blocked('ESTIMATE_COUNTS')
    complete=[r for result in results for r in result['cases'] if r.get('status')=='COMPLETE']
    ready=bool(results) and all(v.get('full_catalogue_ready') and len(v['cases'])==4 and all(r.get('status')=='COMPLETE' for r in v['cases']) for v in results)
    if not ready:return dict(status='BLOCKED_FULL_CATALOGUE_ETA',reason='Missing measurements, timeout/failure or frozen GPR>1000 guard; no subsampling allowed',GPU_counts={str(k):'NO_CPU_SPEEDUP_FROM_GPU_COUNT' for k in (2,3,4)})
    times=[v['wall_seconds'] for v in complete]
    # Explicit rough bounds, not a confidence interval. CPU workers are separately
    # supplied, not inferred from GPU count. Fixed measured-midpoint probes cannot
    # guarantee the worst runtime of extreme hyperparameters or LLM turnaround.
    return dict(status='ROUGH_CPU_SCENARIO_NOT_MEASURED_CAMPAIGN',measured_fit_seconds=[min(times),max(times)],
        fits_per_cell_inner=72,refit_attempts_upper=4,cells_per_seed=cells_per_seed,arms=arms,cpu_workers=cpu_workers,
        GPU_counts={str(k):{str(seeds)+'_seeds':dict(serial_CPU_seconds=[min(times)*72*cells_per_seed*arms*seeds,max(times)*76*cells_per_seed*arms*seeds],
            idealized_parallel_seconds=[min(times)*72*cells_per_seed*arms*seeds/cpu_workers,max(times)*76*cells_per_seed*arms*seeds/cpu_workers]) for seeds in (1,3)} for k in (2,3,4)},
        exclusions='LLM latency/unknown usage, contention, extreme solver settings, IO and incomplete model families; no DL/GPU timing measured')
