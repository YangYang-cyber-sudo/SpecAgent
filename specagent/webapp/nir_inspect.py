"""One dataset-bound, non-training inspection session."""
import uuid
import numpy as np
from .common import STORE,read,write,event,events,digest,sha
from .intake import load_dataset
from .nir_catalog import discover


def inspect_summary(uid,material,root=STORE):
    a,meta=load_dataset(uid,root)
    uploaded=meta.get('chat_upload')
    if uploaded and sha(root/'datasets'/uid/'ORIGINAL_UPLOAD.bin')!=uploaded['original_sha256']:raise ValueError('ORIGINAL_UPLOAD_IDENTITY_DRIFT')
    axis=a['axis'].tolist();qc=meta['diagnostic'];catalog=discover(material,qc['axis_unit'])
    signal=np.asarray(a['X'][0],float);delta=np.diff(signal)
    turning=np.flatnonzero(delta[:-1]*delta[1:]<0)+1
    features=dict(representation=uploaded['representation'] if uploaded else 'UNKNOWN',sample_scope='FIRST_SAMPLE_ONLY',
        min=float(signal.min()),max=float(signal.max()),mean=float(signal.mean()),
        turning_point_indices=turning[:12].tolist(),total_turning_points=int(len(turning)),
        interpretation='Numeric turning points are not verified absorption peaks or chemical identification.')
    bands=[];sources=[]
    if material=='CORN':
        from .corn_science import literature
        # Literature ranges are general only; a declared unit is not verified axis mapping.
        lib=literature();sources=lib['sources']
        bands=[dict(band_id=b['band_id'],target=b['target'],source_ids=b['source_ids'],interpretation=b['interpretation'],
            intervals_nm=b['intervals_nm'],status='LITERATURE_ONLY_NOT_MAPPED_TO_UPLOAD_NOT_VALIDATED') for b in lib['bands']]
    return dict(dataset_id=uid,source_sha256=meta['source_sha256'],packet_sha256=meta['packet_sha256'],
        diagnostic=qc,axis_summary=dict(first=float(axis[0]),last=float(axis[-1]),unit=qc['axis_unit'],mapping='NOT_INDEPENDENTLY_VERIFIED'),
        material_declared=material,material_status='USER_DECLARED_NOT_SPECTRALLY_IDENTIFIED' if material!='UNKNOWN' else 'UNKNOWN_MATERIAL',
        source_declaration=uploaded or dict(source_status='USER_DECLARED_NOT_INDEPENDENTLY_VERIFIED'),signal_features=features,
        candidate_properties=catalog['candidate_properties'],literature_candidates=bands,literature_sources=sources,
        prediction='NO_QUANTITATIVE_INFERENCE_IN_INSPECTION',supervised_metrics='NOT_AVAILABLE',
        limitations=['Material is user declared, not identified by spectra.','Literature intervals are not matched to this upload without verified axis binding.','No new model fitting, quantitative concentration or individual-sample RMSE/R2.'])


def answer(v,question):
    if not isinstance(question,str) or not 1<=len(question.strip())<=2000:raise ValueError('QUESTION_LENGTH')
    q=v['diagnostic'];axis=v['axis_summary'];properties=', '.join(v['candidate_properties']) or '未知，不能自动推断成分'
    text=('本回答仅针对数据集 %s：%s 条光谱，%s 个通道，坐标范围 %s–%s（单位 %s）。'
          '材料标记 %s：%s；这是用户声明而非光谱识别。候选研究性质：%s。'
          '候选文献波段仅为一般假设，未完成与此数据的可信谱轴匹配或实验验证。'
          '仅在数据诊断步骤尚未训练或使用模型；是否有后续合法预测以自动分析报告为准，不能给新样本编造 RMSE 或 R²。'
          % (v['dataset_id'],q['n_samples'],q['channels'],axis['first'],axis['last'],axis['unit'],v['material_declared'],v['material_status'],properties))
    if v['source_declaration'].get('source_category')=='SIMULATED':text='用户声明为模拟测试数据，不能作为真实样品实测。'+text
    if any(x in question.lower() for x in ('文献','依据','出处','来源','citation','literature','source')):
        cited={x for b in v['literature_candidates'] for x in b['source_ids']}
        selected=[s for s in v['literature_sources'] if s['source_id'] in cited]
        text+='\n相关文献：'+'；'.join(s['title']+'（'+s['url']+'）' for s in selected) if selected else '\n当前材料没有已登记的适用文献，不能据此作出波段归属。'
    return dict(answer=text,answer_source='DATASET_DIAGNOSTICS_AND_CURATED_CATALOG_NOT_LLM',dataset_id=v['dataset_id'],
        candidate_ids=[],receipt_ids=[],evidence=[dict(path='INSPECTION.json')],new_fits=0,new_llm_calls=0)


def create(store,uid,material,question):
    if material not in ('CORN','TECATOR','OSSL','UNKNOWN'):raise ValueError('NIR_MATERIAL_INVALID')
    if not isinstance(question,str) or not 1<=len(question.strip())<=2000:raise ValueError('QUESTION_LENGTH')
    info=inspect_summary(uid,material,store.root)
    rid='run_'+uuid.uuid4().hex;p=store.path(rid);p.mkdir()
    value=dict(run_id=rid,mode='LIVE',kind='NIR_INSPECTION_V1',dataset_id=uid,goal=question,material=material,
        dataset_packet_sha256=info['packet_sha256'],source_sha256=info['source_sha256'],budget_max_candidates=0,budget_max_inner_fits=0,
        scope='READ_ONLY_INSPECT_HYPOTHESIS_ONLY_NO_FIT_NO_LLM',created_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())
    write(p/'RUN.json',value);write(p/'INSPECTION.json',info)
    write(p/'STATUS.json',dict(state='COMPLETE',reason='INSPECT_ONLY_NO_SUPERVISED_MODEL'))
    event(p,'INSPECT_COMPLETED','Dataset-bound diagnostics completed; no fit or LLM call.',dataset_id=uid)
    return store.get(rid)

def create_chat(store):
    rid='run_'+uuid.uuid4().hex;p=store.path(rid);p.mkdir()
    write(p/'RUN.json',dict(run_id=rid,mode='LIVE',kind='NIR_CHAT_ONLY_V1',goal='',budget_max_candidates=0,budget_max_inner_fits=0,
        scope='GENERAL_CONVERSATION_NO_FIT',created_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()))
    write(p/'STATUS.json',dict(state='COMPLETE',reason='CHAT_READY'))
    return store.get(rid)

def view_chat(run):
    info=read(run/'RUN.json')
    return dict(run_id=info['run_id'],mode='LIVE',info=info,status=read(run/'STATUS.json'),chat_only=True,
        records=[],plans=[],events=events(run),counts=dict(estimator_invocations=0,inner_fit_attempts=0,llm_transport_attempts=0),
        budget=dict(effective_candidates=0,remaining_candidates=0,authorized_inner_fits=0),scope=info['scope'])


def view(run,root=None):
    if root is None:root=run.parent.parent
    info=read(run/'RUN.json');v=inspect_summary(info['dataset_id'],info['material'],root)
    if v['packet_sha256']!=info['dataset_packet_sha256'] or v['source_sha256']!=info['source_sha256'] or v!=read(run/'INSPECTION.json'):raise ValueError('NIR_INSPECTION_DATA_BINDING_DRIFT')
    return dict(run_id=info['run_id'],mode='LIVE',info=info,status=read(run/'STATUS.json'),inspection=v,
        initial_answer=answer(v,info['goal']),records=[],plans=[],events=events(run),counts=dict(estimator_invocations=0,inner_fit_attempts=0,llm_transport_attempts=0),
        budget=dict(effective_candidates=0,remaining_candidates=0,authorized_inner_fits=0),scope=info['scope'])
