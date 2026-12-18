"""Recomputable research summary: Python measurements separate from LLM claims."""
import json
import shutil
from .common import read,write,metrics,new_output,Blocked
from .checkpoint import inspect
from .hypothesis_evidence import scientific_chain,verified_oof
from .analyzer import aggregate_usage


def summarize(config,snapshot=None):
    from pathlib import Path
    root=Path(config['output']);s=snapshot or inspect(root);records=s['records']
    from .common import digest
    if digest({k:v for k,v in config.items() if k!='config_sha'})!=config['config_sha'] or \
            config['contract']!=s['binding']['contract'] or config['train_binding']['identity']!=s['binding']['training'] or \
            config['source_identity']!=s['source_identity']:
        raise Blocked('SCIENTIFIC_REPORT_CONFIG_SESSION_IDENTITY')
    if config.get('schema')!='CONTROLLED_RUN_CONFIG_V2' and not s['binding']['training']['synthetic']:
        raise Blocked('SCIENTIFIC_REPORT_TEST_CONFIG_ONLY_ON_SYNTHETIC')
    valid=[r for r in records if r['status']=='VALID']
    for r in valid:verified_oof(root,records,r)
    raw_best=min(valid,key=lambda r:r['inner_metrics']['RMSE']) if valid else None
    def criterion(r):
        if 'v24_options' not in config['contract']:return r['inner_metrics']['RMSE']
        index=records.index(r);return read(root/('candidate_%03d'%index)/'selection_evidence.json')['score']
    best=min(valid,key=criterion) if valid else None
    if 'adaptive_options' in config['contract']:
        from .adaptive import rank_rows
        rows=[]
        for r in valid:
            i=records.index(r);e=read(root/('candidate_%03d'%i)/'selection_evidence.json')
            rows.append(dict(index=i,status='VALID',candidate_id=r['candidate_id'],pooled_rmse=r['inner_metrics']['RMSE'],worst_recipe_rmse=e['worst_recipe_RMSE'],soft_score=e['score'],groups=e['groups']))
        ordered=rank_rows(rows,s['active_selection']);best=records[ordered[0]['index']] if ordered else None
    chain=scientific_chain(root,records,s['requests'],s['applied'])
    from .runtime_contract import effective_route
    route=effective_route(config['contract'],s['cursor'])
    for row in chain:
        q=s['requests'][row['request_id']]['request']
        row.update(decision_environment=q['decision_environment'],decision_model=q['model'])
    events=[json.loads(line) for line in (root/'search_events.jsonl').read_text(encoding='utf-8').splitlines()] if (root/'search_events.jsonl').exists() else []
    proposals=[e for e in events if e['event']=='V2_PROPOSAL']
    diagnostics=root/'diagnostics/TRAIN_DIAGNOSTICS.json'
    truth_scope='SELECTION_INNER_CV_NOT_INDEPENDENT_GENERALIZATION'
    artificial=bool(s['binding']['training']['synthetic'] or 'ARTIFICIAL' in config['train_binding'].get('source',{}).get('exposure',''))
    return dict(schema='SCIENTIFIC_REPORT_V21',status=s['status'],
        evidence_kind='ARTIFICIAL_TEST_FIXTURE_NOT_SCIENTIFIC_RESULT' if artificial else 'SOURCE_BOUND_DEVELOPMENT_EXECUTION',
        task=dict(dataset=config['contract']['dataset_id'],seed=config['contract']['seed'],
            target=config['train_binding']['identity']['target'],unit=config['train_binding']['identity']['unit'],
            training_identity=config['train_binding']['identity'],inner_split=config['train_binding']['cell']),
        method=config['contract']['method'],initialization_mode=config['contract']['initialization_mode'],
        training_diagnostics=read(diagnostics)['summary'] if diagnostics.exists() else 'NOT_GENERATED',
        diagnostic_information_available_to_llm=config['contract']['method']!='AGENT_NO_DIAGNOSTICS_V2',
        python_measurements=dict(metric_scope=truth_scope,best_configuration=best['candidate'] if best else None,
            best_inner_metrics=best['inner_metrics'] if best else None,
            selection_policy=s.get('active_selection') or config['contract'].get('v24_options',{}).get('selection','POOLED_RMSE_V1'),
            selection_score=criterion(best) if best and not s.get('active_selection') else None,
            raw_pooled_champion=raw_best['candidate_id'] if raw_best else None,
            candidate_attempts=len(records),valid_candidates=len(valid),
            actual_estimator_invocations=s['model_invocations'],inner_fit_attempts=sum(f['phase']=='INNER' for f in s['fits']),
            final_refit_attempts=sum(f['phase']=='FINAL_REFIT' for f in s['fits']),
            failed_fit_attempts=sum(f['status']=='FAILED' for f in s['fits']),unknown_fit_attempts=sum(f['status']=='STARTED' for f in s['fits']),
            python_active_seconds=s['active_seconds']),
        scientific_decision_chain=chain,executed_tools=sorted(set(e.get('optimizer','FIXED_INITIAL4') for e in proposals)),
        failed_candidates=[r for r in records if r['status']!='VALID'],
        plan_execution_events=[e for e in events if e['event'] in ('V2_EXECUTION_RESULT','GLOBAL_EXPLORATION_SAFEGUARD','PLAN_UNREALIZABLE_FALLBACK_GLOBAL','OPERATOR_CANCEL_NO_LLM_ATTRIBUTION')],
        relay=dict(requests_generated=len(s['requests']),raw_submissions=len(s['usage']),
            rejected_submissions=sum(item['status']=='REJECTED' for a in s['applied'].values() for item in a.values()),
            usage=aggregate_usage(s['usage'],bool(s['requests'])),
            model=route['model'],initial_contract_model=config['contract']['model'],server_environment='SERVER_DSH_PYTHON',decision_environment=route['decision_environment'],
            human_handoffs_required=any(e['request']['decision_environment']=='LOCAL_DSH_HARNESS' for e in s['requests'].values()),human_time='UNKNOWN',human_scientific_edits='UNKNOWN_NOT_ATTESTED',
            autonomy='SERVER_NATIVE_JSON_SUBMISSION;NO_UNATTESTED_ZERO_HUMAN_CLAIM' if route['decision_environment']=='SERVER_DSH_SELF' else 'FILE_RELAY_REQUIRES_OPERATOR;NOT_ZERO_HUMAN_INTERVENTION',
            attestation='RAW_BYTES_AND_OPERATOR_PROVENANCE_NOT_PROVIDER_API_ATTESTATION'),
        reproducibility=dict(config_sha=config['config_sha'],source_identity=config['source_identity'],environment=config['environment']),
        independent_outer='NOT_RUN_IN_THIS_REPORT;USE_SEPARATE_SCORE_RECEIPTS',final_holdout='NOT_RUN_NOT_READ',
        conclusions=dict(verified='Recorded executions, fold-local measurements and any explicitly matched local contrasts only.',
            unverified='LLM rationale, mechanism, expected improvement, external generalization and Agent benefit.',
            p_values='NOT_COMPUTED',agent_incremental_value='NOT_ESTABLISHED_BY_INNER_SELECTION'),
        limitations=['Seed42 and these tasks are retrospective development.',
            'A local preprocessing contrast is not proof of beating the best model or BO.',
            'No matched control means insufficient evidence; unmeasured candidate performance is unknown.',
            'Three inner folds have overlapping training samples; support is descriptive, not independent replication.'])


def markdown(value):
    m=value['python_measurements'];lines=['# SpecAgent 科研建模报告 V2.1','',
        '证据类型：'+value['evidence_kind'],'','## Python 实测事实','',
        '- 任务：'+str(value['task']['dataset'])+'；目标：'+str(value['task']['target'])+'；单位：'+str(value['task']['unit']),
        '- 状态：'+value['status']+'；方法：'+value['method'],
        '- 评价口径：'+m['metric_scope'],
        '- 最佳 INNER 指标：'+json.dumps(m['best_inner_metrics'],ensure_ascii=False),
        '- 候选 / INNER fit / 最终 refit：%d / %d / %d'%(m['candidate_attempts'],m['inner_fit_attempts'],m['final_refit_attempts']),
        '- 实际优化工具：'+', '.join(value['executed_tools']),
        '- 独立 outer：NOT_RUN_IN_THIS_REPORT；final holdout：NOT_RUN_NOT_READ。','',
        '## 诊断与科学解释','',
        '诊断来自当前训练侧统计，见 SCIENTIFIC_REPORT.json 和 TRAIN_OVERVIEW.svg。化学机理 UNVERIFIED；SD不是置信区间。',
        '以下理由为原始LLM/脚本声明，不能当作Python实测事实。','']
    for i,row in enumerate(value['scientific_decision_chain']):
        lines+=['### 决策 %d'%(i+1),'','- REQUEST：'+row['request_id'],
            '- 假设（未经验证的原始声明）：'+row['hypothesis'].replace('\n',' ').replace('<','&lt;'),
            '- 决策理由（原始声明）：'+row['operational_reason'].replace('\n',' ').replace('<','&lt;'),
            '- 工具：'+row['tool']+'；实际执行：'+str(len(row['executed_records']))+' 个候选',
            '- Python假设评价：'+row['evaluation']['status'],
            '- 证据范围：'+row['evaluation'].get('reason',row['evaluation'].get('policy',{}).get('inference','UNKNOWN')),
            '- 下一轮 REQUEST：'+str(row['next_request_id']),'']
    lines+=['## 计算成本、人工与局限','',
        'LLM可核验用量：'+json.dumps(value['relay']['usage'],ensure_ascii=False),
        ('当前由服务器DSH原生提交JSON；历史LOCAL声明保留。' if value['relay']['decision_environment']=='SERVER_DSH_SELF' else '本地文件桥需要人工交接。')+'已记录REQUEST与RAW提交；人工耗时/额外模型决策UNKNOWN，不能声称已证明完全零人工。',
        '原始配置、失败、每轮模型/预处理/参数与实际结果、RAW SHA及引用见JSON和原始会话。',
        '当前报告不证明Agent提分、外部泛化、化学因果或统计显著性。']
    return '\n'.join(lines)+'\n'


def export_report(config,out,snapshot=None):
    from pathlib import Path
    value=summarize(config,snapshot);target=new_output(out)
    write(target/'SCIENTIFIC_REPORT.json',value)
    with (target/'SCIENTIFIC_REPORT.md').open('x',encoding='utf-8') as f:f.write(markdown(value))
    chart=Path(config['output'])/'diagnostics/TRAIN_OVERVIEW.svg'
    if chart.exists():shutil.copy2(chart,target/chart.name)
    return value
