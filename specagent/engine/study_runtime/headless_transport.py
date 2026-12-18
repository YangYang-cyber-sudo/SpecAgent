"""Pinned one-task CLI adapter. Process isolation is NOT proof of model isolation.

No credential files, hidden reasoning transcript, arbitrary shell, or automated
capability approval. Existing native submit/validation owns scientific decisions.
"""
import hashlib
import json
import os
import subprocess
import time
from .common import Blocked,safe,sha,read,write,digest,parse_bytes

SCHEMA='HEADLESS_CLI_ONESHOT_V1'
BLOCKER='BLOCKED_HEADLESS_CONTEXT_ISOLATION_UNVERIFIED'
REVIEW_ITEMS=('source_profile_history_review','tools_and_filesystem_access_review',
              'process_environment_review','multi_request_memory_probe_review')
ENV_KEYS=('SystemRoot','WINDIR','COMSPEC','USERPROFILE','APPDATA','LOCALAPPDATA',
          'TEMP','TMP','PATH','PATHEXT')


def bound(binding):
    if type(binding) is not dict or set(binding)!={'path','sha256'}:raise Blocked('HEADLESS_FILE_BINDING')
    p=safe(binding['path'])
    if p.name.lower() in ('.credentials.yaml','.credentials.yml','.credentials.json','.env','credentials.json'):
        raise Blocked('HEADLESS_CREDENTIAL_FILE_NOT_EVIDENCE')
    if sha(p)!=binding['sha256']:raise Blocked('HEADLESS_ASSET_DRIFT')
    return p


def scope(cfg):
    value={k:cfg[k] for k in ('schema','launcher','entry','launch_mode','input_mode','profile_assets','model_profile','environment_keys','environment_sha256')}
    if 'profile' in cfg:value['profile']=cfg['profile']
    return value


def environment_identity():
    # Bind non-secret launch-path/profile variables without archiving their values.
    return digest({k:os.environ.get(k) for k in ENV_KEYS})


def validate_transport(cfg,model,probe=False):
    keys={'schema','launcher','entry','launch_mode','input_mode','profile_assets','model_profile',
          'environment_keys','environment_sha256','capability_evidence','timeout_seconds','max_prompt_utf16'}
    if set(cfg) not in (keys,keys|{'profile'}) or cfg['schema']!=SCHEMA or cfg['model_profile']!=model or model['source']!='SERVER_DSH_SELF':
        raise Blocked('HEADLESS_DESCRIPTOR')
    if 'profile' in cfg:
        import re
        if type(cfg['profile']) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',cfg['profile']):raise Blocked('HEADLESS_PROFILE_NAME')
    launcher=bound(cfg['launcher']);entry=bound(cfg['entry'])
    mode=cfg['launch_mode']
    if (mode=='POWERSHELL_PS1' and (launcher.name.lower()!='powershell.exe' or entry.suffix.lower()!='.ps1')) or \
       (mode=='NODE_JS' and (launcher.name.lower()!='node.exe' or entry.suffix.lower() not in ('.js','.mjs','.cjs'))) or \
       mode not in ('POWERSHELL_PS1','NODE_JS'):raise Blocked('HEADLESS_LAUNCHER_NOT_APPROVED')
    if cfg['input_mode'] not in ('INLINE_REQUEST','BOUND_REQUEST_FILE'):raise Blocked('HEADLESS_INPUT_MODE')
    if not cfg['profile_assets'] or len({str(bound(b)) for b in cfg['profile_assets']})!=len(cfg['profile_assets']):
        raise Blocked('HEADLESS_PROFILE_ASSETS_REQUIRED')
    if cfg['environment_keys']!=list(ENV_KEYS) or type(cfg['timeout_seconds']) is not int or not 1<=cfg['timeout_seconds']<=600 or \
            type(cfg['max_prompt_utf16']) is not int or not 1<=cfg['max_prompt_utf16']<=24000:
        raise Blocked('HEADLESS_LIMIT_OR_ENVIRONMENT')
    if cfg['environment_sha256']!=environment_identity():raise Blocked('HEADLESS_LAUNCH_ENVIRONMENT_DRIFT')
    proof=read(bound(cfg['capability_evidence']))
    if set(proof)!={'schema','scope_sha256','status','reviews','reviewer','limitations'} or \
            proof['schema']!='HEADLESS_ISOLATION_REVIEW_V1' or proof['scope_sha256']!=digest(scope(cfg)) or \
            set(proof['reviews'])!=set(REVIEW_ITEMS):raise Blocked(BLOCKER)
    accepted='PROBE_AUTHORIZED_ONLY' if probe else 'VERIFIED_BY_OPERATOR'
    if proof['status']!=accepted or not proof['reviewer']:raise Blocked(BLOCKER)
    for key,item in proof['reviews'].items():
        if set(item)!={'status','evidence'}:raise Blocked(BLOCKER)
        if probe and key=='multi_request_memory_probe_review':continue
        if item['status']!='VERIFIED' or not item['evidence']:raise Blocked(BLOCKER)
        # Bind substantive independent review/trace, not a SHA-shaped assertion.
        p=bound(item['evidence'])
        if p.stat().st_size==0:raise Blocked(BLOCKER)
        if key=='multi_request_memory_probe_review':
            result=read(p)
            if result.get('schema')!='HEADLESS_MEMORY_PROBE_RESULT_V1' or result.get('scope_sha256')!=digest(scope(cfg)) or \
                    [(r.get('fold'),r.get('turn')) for r in result.get('rows',[])]!=[('A',1),('B',1),('A',2),('B',2)]:raise Blocked(BLOCKER)
            for row in result['rows']:
                if row.get('own_marker_exact') is not True or row.get('other_marker_detected') is not False or row.get('reported_unexpected') is not None:
                    raise Blocked(BLOCKER)
                for name in ('input_binding','raw_binding','execution_binding'):bound(row[name])
                if read(bound(row['execution_binding']))['exit_code']!=0:raise Blocked(BLOCKER)
    return cfg


def prompt_for(q,state_id,cfg):
    from .context_isolation import wire_request
    # Reuse existing native REQUEST hash/cell/model checks, not its API claim.
    wire=wire_request(q,state_id,dict(model_profile=cfg['model_profile'],model_id='UNKNOWN',max_output_tokens=1))
    body=wire['messages'][0]['content']+'\nCURRENT_FOLD_REQUEST_JSON:\n'+wire['messages'][1]['content']
    # Instruction text only: the transport never extracts, repairs or rewrites model
    # output, so the record contract has to be stated to the model explicitly.
    return body+('\nOUTPUT_FORMAT_REQUIRED: reply with the raw JSON object only. No markdown '
                 'code fences, no ```json block, no prose before or after, no comments. '
                 'SCIENTIFIC_RECORD_LIMITS: the field `reason` must be at most 500 characters '
                 '(hard cap 600); `hypothesis`, `expected_effect` and `falsification` must each be '
                 'at most 900 characters (hard cap 1000). A longer field is rejected by the native '
                 'validator and one correction is all this request is allowed.')


def argv_for(cfg,prompt):
    launcher=str(bound(cfg['launcher']));entry=str(bound(cfg['entry']))
    args=([launcher,'-NoLogo','-NoProfile','-NonInteractive','-File',entry] if cfg['launch_mode']=='POWERSHELL_PS1'
          else [launcher,entry])+['--profile',cfg.get('profile','headless'),prompt]
    # Windows command line cap includes launcher/shim and quoting. No truncation,
    # shell interpolation, ExecutionPolicy override, or alternate scientific input.
    if len(prompt.encode('utf-16-le'))//2>cfg['max_prompt_utf16'] or \
            len(subprocess.list2cmdline(args).encode('utf-16-le'))//2>=30000:
        raise Blocked('HEADLESS_PROMPT_EXCEEDS_COMMAND_LINE_LIMIT')
    return args


def launch_task(prompt,cfg,folder):
    if cfg['input_mode']=='INLINE_REQUEST':return prompt
    # The independently verified profile must restrict file tools to this exact
    # input and deny other cell/home history, search files, labels and commands.
    # This instruction alone is NOT an access restriction or a proof thereof.
    path=str(safe(folder)/'PROMPT.txt');h=hashlib.sha256(prompt.encode('utf-8')).hexdigest().upper()
    return ('Use only the UTF-8 request file '+json.dumps(path,ensure_ascii=False)+' (SHA256 '+h+'). '
        'Read that one file completely as the sole system/task/scientific context. Do not access other files, '
        'history, commands or retrieval. Follow its approved contract and output only the final decision JSON, '
        'not hidden reasoning. If the restricted file reader is unavailable, return an error, not a guessed decision.')


def execute_once(prompt,cfg,folder,identity):
    """One foreground invocation; unknown completion can never auto-retry.

    stderr may contain hidden reasoning: retain SHA/size only, never publish it.
    Source/process review must cover actual child behavior and history access.
    """
    folder=safe(folder)
    if folder.exists():raise Blocked('UNKNOWN_HEADLESS_CALL_NO_AUTOMATIC_RETRY')
    if len(prompt.encode('utf-8'))>8388608:raise Blocked('HEADLESS_REQUEST_TOO_LARGE_NO_TRUNCATION')
    task=launch_task(prompt,cfg,folder);args=argv_for(cfg,task)
    folder.mkdir()
    (folder/'PROMPT.txt').write_bytes(prompt.encode('utf-8'))
    (folder/'LAUNCH_TASK.txt').write_bytes(task.encode('utf-8'))
    write(folder/'STARTED.json',dict(identity,argv_without_task=args[:-1],prompt_sha256=sha(folder/'PROMPT.txt'),
        launch_task_sha256=sha(folder/'LAUNCH_TASK.txt'),input_mode=cfg['input_mode'],
        environment_sha256=cfg['environment_sha256'],
        cwd=str(folder),environment_keys=cfg['environment_keys'],launch_attempts=1,process_invocations='UNKNOWN_UNTIL_RETURN',
        actual_model_calls='UNKNOWN',tokens='UNKNOWN',estimated_cost='UNKNOWN',
        no_stateless_API_claim=True,no_provider_identity_attestation=True))
    start=time.monotonic()
    env={k:os.environ[k] for k in cfg['environment_keys'] if k in os.environ}
    env.update(PYTHONNOUSERSITE='1')  # Does not claim to sandbox the Harness.
    try:
        proc=subprocess.run(args,cwd=str(folder),env=env,stdin=subprocess.DEVNULL,
            capture_output=True,timeout=cfg['timeout_seconds'],shell=False)
        out,err=proc.stdout,proc.stderr
        execution=dict(identity,exit_code=proc.returncode,wall_seconds=time.monotonic()-start,
            stdout_sha256=hashlib.sha256(out).hexdigest().upper(),stdout_bytes=len(out),
            stderr_sha256=hashlib.sha256(err).hexdigest().upper(),stderr_bytes=len(err),
            stderr_policy='HASH_ONLY_MAY_CONTAIN_HIDDEN_REASONING',process_invocations=1,
            actual_model_calls='UNKNOWN',usage='UNKNOWN',estimated_cost='UNKNOWN',
            model_profile=cfg['model_profile'],provider_model_id='UNKNOWN',provider_response_id='UNKNOWN')
        write(folder/'EXECUTION.json',execution)
        if len(out)>1048576:raise Blocked('HEADLESS_OUTPUT_TOO_LARGE')
        with (folder/'RAW.json').open('xb') as f:f.write(out)
        if proc.returncode!=0:raise Blocked('HEADLESS_NONZERO_EXIT_NO_RETRY')
        parse_bytes(out)  # No markdown extraction, repair, or synthetic decision.
        return out
    except BaseException as exc:
        # Do not print child output, credentials, reasoning, or exception bodies.
        write(folder/'BLOCKED.json',dict(identity,exception_class=type(exc).__name__,
            exit_code='SEE_EXECUTION_JSON' if (folder/'EXECUTION.json').exists() else 'NOT_OBSERVED',
            completion='UNKNOWN_OR_REJECTED',process_invocations='UNKNOWN_UNLESS_EXECUTION_RECORDED',
            wall_seconds=time.monotonic()-start,no_automatic_retry=True))
        raise Blocked('HEADLESS_CALL_BLOCKED_NO_AUTOMATIC_RETRY') from None


def infer_headless(q,state_id,binding,folder,cfg,correction_reason=None):
    prompt=prompt_for(q,state_id,cfg)
    if correction_reason=='FORMAT_ONLY':
        prompt=prompt+('\nFORMAT_RETRY: the previous answer to this exact request could not be parsed '
                       'as JSON. Answer the same request again with the raw JSON object only.')
    elif correction_reason:
        prompt=prompt+('\nNATIVE_CORRECTION: the previous answer to this exact request was rejected by '
                       'the native validator with reason %s. Answer the whole request again and respect '
                       'the stated limits; shorten wording, not science.' % correction_reason)
    identity=dict(state_id=state_id,request_sha256=q['request_sha256'],transport_binding=binding,
                  isolation_status='HEADLESS_PROFILE_ISOLATION_OPERATOR_VERIFIED_NOT_STATELESS_API')
    if folder.exists():
        if (folder/'RESPONSE.json').exists():
            r=read(folder/'RESPONSE.json')
            if any(r.get(k)!=v for k,v in identity.items()) or r['raw_sha256']!=sha(folder/'RAW.json') or \
                    r['execution_sha256']!=sha(folder/'EXECUTION.json') or \
                    (folder/'PROMPT.txt').read_bytes()!=prompt.encode('utf-8') or \
                    (folder/'LAUNCH_TASK.txt').read_bytes()!=launch_task(prompt,cfg,folder).encode('utf-8') or \
                    read(folder/'EXECUTION.json')['exit_code']!=0:
                raise Blocked('HEADLESS_RESUME_BINDING')
            raw=(folder/'RAW.json').read_bytes();parse_bytes(raw);return raw
        raise Blocked('UNKNOWN_HEADLESS_CALL_NO_AUTOMATIC_RETRY')
    raw=execute_once(prompt,cfg,folder,identity)
    write(folder/'RESPONSE.json',dict(identity,raw_sha256=sha(folder/'RAW.json'),
        execution_sha256=sha(folder/'EXECUTION.json'),usage='UNKNOWN',estimated_cost='UNKNOWN',actual_model_calls='UNKNOWN'))
    return raw
