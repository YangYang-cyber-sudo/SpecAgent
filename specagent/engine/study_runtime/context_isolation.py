"""Single-request stateless inference transport; unavailable Harness APIs fail closed.

No claim that a model can clear its own chat history. Server-side statelessness
must be independently verified for the exact endpoint; none is bundled here.
"""
import json
import os
import time
import urllib.request
import urllib.parse
from .common import Blocked,read,write,sha,safe,digest,parse_bytes


def bound_json(binding):
    if type(binding) is not dict or set(binding)!={'path','sha256'}:raise Blocked('TRANSPORT_BINDING')
    path=safe(binding['path'])
    if sha(path)!=binding['sha256']:raise Blocked('TRANSPORT_BINDING_DRIFT')
    return read(path)


def load_transport(binding,model):
    if not binding:raise Blocked('BLOCKED_FRESH_LLM_TRANSPORT_UNVERIFIED')
    cfg=bound_json(binding)
    if cfg.get('schema')=='HEADLESS_CLI_ONESHOT_V1':
        from .headless_transport import validate_transport
        return validate_transport(cfg,model)
    if set(cfg)!={'schema','endpoint','model_id','model_profile','network_authorized','server_history',
                  'capability_evidence','api_key_env','timeout_seconds','max_output_tokens'} or cfg['schema']!='STATELESS_CHAT_COMPLETIONS_V1':
        raise Blocked('BLOCKED_FRESH_LLM_TRANSPORT_UNVERIFIED')
    if cfg['network_authorized'] is not True or cfg['server_history']!='NONE_VERIFIED' or cfg['model_profile']!=model or model['source']!='SERVER_DSH_SELF':
        raise Blocked('BLOCKED_FRESH_LLM_TRANSPORT_UNVERIFIED')
    url=urllib.parse.urlsplit(cfg['endpoint'])
    if url.username or url.password or url.fragment or url.query or not url.hostname or not url.path or \
            (url.scheme!='https' and not (url.scheme=='http' and url.hostname in ('127.0.0.1','localhost','::1'))):
        raise Blocked('TRANSPORT_TLS_OR_LOCALHOST_REQUIRED')
    if type(cfg['model_id']) is not str or cfg['model_id'] in ('','UNKNOWN') or \
            type(cfg['timeout_seconds']) is not int or not 1<=cfg['timeout_seconds']<=180 or \
            type(cfg['max_output_tokens']) is not int or not 1<=cfg['max_output_tokens']<=4096:
        raise Blocked('TRANSPORT_MODEL_OR_LIMITS')
    proof=bound_json(cfg['capability_evidence'])
    if set(proof)!={'schema','endpoint','model_id','model_profile','status','no_hidden_history','no_cross_request_memory','basis'} or \
            proof['schema']!='STATELESS_ENDPOINT_VERIFICATION_V1' or proof['status']!='VERIFIED_BY_OPERATOR' or \
            proof['endpoint']!=cfg['endpoint'] or proof['model_id']!=cfg['model_id'] or proof['model_profile']!=model or \
            proof['no_hidden_history'] is not True or proof['no_cross_request_memory'] is not True or not proof['basis']:
        raise Blocked('BLOCKED_FRESH_LLM_TRANSPORT_UNVERIFIED')
    if cfg['api_key_env'] is not None and (type(cfg['api_key_env']) is not str or not cfg['api_key_env']):raise Blocked('TRANSPORT_CREDENTIAL_ENV_NAME')
    return cfg


def wire_request(q,state_id,cfg):
    if q['state_id']!=state_id or digest(q['payload'])!=q['input_sha'] or \
            digest({k:v for k,v in q.items() if k!='request_sha256'})!=q['request_sha256'] or q['model']!=cfg['model_profile']:
        raise Blocked('LLM_CELL_CONTEXT_MISMATCH')
    # No previous_response_id, shared conversation/session, retrieved memory or
    # transcript is accepted. This complete request contains this cell's feedback.
    return dict(model=cfg['model_id'],max_tokens=cfg['max_output_tokens'],messages=[
        dict(role='system',content='You are the spectral scientific decision maker. Read only this request. Return exactly one CONTROLLED_AGENT_DECISION_V2 JSON object with all request.decision_keys, bound request_sha256, model and decision_environment copied exactly. Choose only allowed cards/plans. Do not invent measurements. Give concise scientific rationale, not hidden chain of thought.'),
        dict(role='user',content=json.dumps(q,ensure_ascii=False,allow_nan=False,sort_keys=True))])


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):raise Blocked('TRANSPORT_REDIRECT_DENIED')


def infer(q,state_id,transport_binding,folder,correction_reason=None):
    cfg=load_transport(transport_binding,q['model']);folder=safe(folder)
    if cfg['schema']=='HEADLESS_CLI_ONESHOT_V1':
        from .headless_transport import infer_headless
        return infer_headless(q,state_id,transport_binding,folder,cfg,correction_reason)
    if folder.exists():
        if (folder/'RESPONSE.json').exists() and (folder/'RAW.json').exists():
            receipt=read(folder/'RESPONSE.json')
            if receipt['request_sha256']!=q['request_sha256'] or receipt['transport_binding']!=transport_binding or sha(folder/'RAW.json')!=receipt['raw_sha256'] or \
                    sha(folder/'PROVIDER_RESPONSE.json')!=receipt['provider_response_sha256'] or \
                    read(folder/'PROVIDER_RESPONSE.json')['choices'][0]['message']['content'].encode('utf-8')!=(folder/'RAW.json').read_bytes():
                raise Blocked('TRANSPORT_RESUME_BINDING')
            return (folder/'RAW.json').read_bytes()
        raise Blocked('UNKNOWN_PROVIDER_CALL_NO_AUTOMATIC_RETRY')
    key=os.environ.get(cfg['api_key_env']) if cfg['api_key_env'] else None
    if cfg['api_key_env'] and not key:raise Blocked('API_KEY_NOT_CONFIGURED')
    wire=wire_request(q,state_id,cfg);folder.mkdir()
    write(folder/'WIRE_REQUEST.json',wire)
    write(folder/'STARTED.json',dict(request_sha256=q['request_sha256'],state_id=state_id,
        transport_binding=transport_binding,wire_sha256=digest(wire),provider_calls='UNKNOWN_UNTIL_RESPONSE',
        isolation_status='CLIENT_REQUEST_ISOLATED_SERVER_STATELESS_CAPABILITY_BOUND',not_provider_identity_attestation=True))
    headers={'Content-Type':'application/json'}
    if key:headers['Authorization']='Bearer '+key
    start=time.monotonic()
    try:
        request=urllib.request.Request(cfg['endpoint'],json.dumps(wire,ensure_ascii=False,allow_nan=False).encode('utf-8'),headers=headers,method='POST')
        # Default HTTPSHandler verifies certificates; no custom SSL bypass.
        opener=urllib.request.build_opener(NoRedirect)
        with opener.open(request,timeout=cfg['timeout_seconds']) as response:
            raw=response.read(1048577)
        if len(raw)>1048576 or (key and key.encode() in raw):raise Blocked('PROVIDER_RESPONSE_SIZE_OR_SECRET_EXPOSURE')
        provider=parse_bytes(raw)
        if provider.get('model')!=cfg['model_id']:raise Blocked('PROVIDER_MODEL_IDENTITY_MISMATCH')
        choice=provider['choices'][0]['message']
        if choice.get('refusal') or choice.get('tool_calls') or not isinstance(choice.get('content'),str):raise Blocked('PROVIDER_REFUSAL_OR_NON_TEXT')
        content=choice['content'].encode('utf-8');parse_bytes(content)
        with (folder/'PROVIDER_RESPONSE.json').open('xb') as f:f.write(raw)
        with (folder/'RAW.json').open('xb') as f:f.write(content)
        write(folder/'RESPONSE.json',dict(request_sha256=q['request_sha256'],transport_binding=transport_binding,
            state_id=state_id,raw_sha256=sha(folder/'RAW.json'),provider_response_sha256=sha(folder/'PROVIDER_RESPONSE.json'),
            provider_model=provider.get('model','UNKNOWN'),response_id=provider.get('id','UNKNOWN'),
            usage=provider.get('usage','UNKNOWN'),estimated_cost='UNKNOWN',wall_seconds=time.monotonic()-start,
            isolation_status='CLIENT_REQUEST_ISOLATED_SERVER_STATELESS_CAPABILITY_BOUND',
            server_capability_independently_supplied_not_generated=True))
        return content
    except Exception as exc:
        # Never write exception bodies/headers which might echo a credential.
        write(folder/'BLOCKED.json',dict(status='BLOCKED',exception_class=type(exc).__name__,
            provider_call_completion='UNKNOWN',wall_seconds=time.monotonic()-start,no_automatic_retry=True))
        raise Blocked('LLM_TRANSPORT_BLOCKED_NO_AUTOMATIC_RETRY') from None
