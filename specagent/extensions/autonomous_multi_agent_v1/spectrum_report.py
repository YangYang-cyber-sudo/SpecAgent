"""Plain-language report generated only from recorded workflow evidence."""

def render(report):
    d=report.get('diagnosis') or {};o=report.get('historical_oof_figures') or {};m=report.get('m5_candidate') or {}
    lines=['# SpecAgent 光谱分析报告','', '范围：研究用途；无独立验证的证明。', '', '## 输入与质量',
           '- 样本数：'+str(d.get('n_samples','UNKNOWN')), '- 通道数：'+str(d.get('channels','UNKNOWN')), '- 谱轴单位：'+str(d.get('axis_unit','UNKNOWN')), '- 输入诊断：'+str(d.get('status','UNKNOWN')), '- 材料身份：'+str(d.get('chemical_identity','UNKNOWN')), '', '## 候选路由']
    for r in report.get('unified_candidates',[]):lines.append('- '+str(r.get('name','UNKNOWN'))+'：'+str(r.get('status','UNKNOWN')))
    lines.append('- 分类模型：'+str((report.get('classification_result') or {}).get('status','ABSTAIN'))+'；原因 '+str((report.get('classification_result') or {}).get('abstain_reason','UNKNOWN')))
    lines += ['', '## 模型输出与预处理']
    if m:
        lines.append('- M5 水分：'+str(m.get('status','UNKNOWN')))
        if m.get('status')=='RESEARCH_CANDIDATE_PREDICTION' and m.get('viewer_prediction_allowed') is True and (m.get('critic_review') or {}).get('accepted') is True and 'prediction' in m:
            lines.append('- 已审核的研究候选原始输出：'+str(m['prediction'])+'；单位 '+str(m.get('unit','UNKNOWN'))+'；基准 '+str(m.get('basis','UNKNOWN')))
        lines.append('- 预处理：'+str(m.get('preprocessing','UNKNOWN')))
    for r in report.get('cordoba_preview') or []:
        lines.append('- Córdoba '+str(r.get('target','UNKNOWN'))+'：'+str(r.get('status','UNKNOWN')))
        if r.get('status')=='RESEARCH_PREVIEW_UNVALIDATED' and r.get('viewer_prediction_allowed') is True and (r.get('critic_review') or {}).get('accepted') is True and 'prediction' in r:
            lines.append('  - 研究输出：'+str(r['prediction'])+'；单位 '+str(r.get('unit','UNKNOWN'))+'；基准 '+str(r.get('basis','UNKNOWN')))
    lines += ['', '## 各目标执行证据']
    shadow=(report.get('development_shadow') or {}).get('targets',[])
    entries=([m] if m else [])+(report.get('cordoba_preview') or [])+shadow
    for target in ('moisture','oil','protein','starch'):
        selected=[r for r in entries if str(r.get('target','')).lower().replace('_raw','')==target]
        if not selected:
            lines.append('- '+target+'：ABSTAIN；模型、预处理、适用性及收据 UNKNOWN')
            continue
        for r in selected:
            lines.append('- '+target+'：'+str(r.get('status','UNKNOWN'))+'；模型 '+str(r.get('model_id','UNKNOWN'))+'；SHA256 '+str(r.get('model_sha256','UNKNOWN')))
            lines.append('  - 实际预测调用：'+str(r.get('model_predict_called','NOT_RUN'))+'；预处理：'+str(r.get('preprocessing','UNKNOWN'))+'；适用性：'+str(r.get('applicability','UNKNOWN')))
            lines.append('  - Critic：'+str(r.get('critic_review',r.get('critic_check','NOT_RUN')))+'；收据：'+('MULTI_AGENT_REPORT.json / receipt' if r.get('receipt') else 'UNKNOWN')+'；不可用原因：'+str(r.get('abstain_reason') or r.get('reason') or 'NONE_RECORDED'))
    lines += ['', '## 独立状态', '- 推理状态：'+str(report.get('inference_status','UNKNOWN')), '- 研究状态：'+str(report.get('study_status','UNKNOWN'))]
    for target, statuses in (report.get('task_statuses') or {}).items():
        lines.append('- '+str(target)+'：'+(', '.join(str(x.get('status','UNKNOWN')) for x in statuses) if statuses else 'ABSTAIN'))
    lines += ['', '## 化学、贡献与审核', '- 化学归属：UNKNOWN，除非独立的证据收据另有支持。','- Critic：'+str(report.get('critic','UNKNOWN')),'- 停止原因：'+str(report.get('stop_reason','UNKNOWN')),'- 反馈与重分析：参见 MULTI_AGENT_TRACE.jsonl。','', '## 图表与历史参考', '- 当前运行图表见 MULTI_AGENT_REPORT.json 的 figures。','- 历史开发集 OOF 图状态：'+str(o.get('status','UNKNOWN'))+'；不是当前样本真值，也不一定验证当前模型。']
    for f in o.get('files',[]):lines.append('- '+str(f.get('path','UNKNOWN')))
    lines += ['', '## 局限', '- 单条无标签光谱没有真实化验值；不可由此生成新样本误差。','- 不支持的成分、材料身份及化学解释保持 UNKNOWN 或 ABSTAIN。','']
    return '\n'.join(lines)
