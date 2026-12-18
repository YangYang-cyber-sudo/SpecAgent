"""0-fit prefix cost and decision-contract replay; no unmeasured scores."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from study_runtime.common import read,write,sha,new_output,clone
from study_runtime.continuation_cost import forecast,progress,plateau,validate_continuation,signed_percent

def run(source,out):
    source=Path(source);target=new_output(out);reports={p.name.replace('.COST_REPORT.json',''):read(p) for p in (source/'cost_reports').glob('*.json')}
    comparisons=[];replays=[]
    for task in ('MELAMINE','TECATOR'):
        current=reports['V2.8.1_'+task+'_AGENT']
        for version in ('V2.7','V2.8'):
            baseline=reports[version+'_'+task+'_AGENT'];wall=current['costs']['active_process_wall_seconds'];old=baseline['costs']['active_process_wall_seconds']
            comparisons.append(dict(task=task,baseline=version,
                RMSE_percent=signed_percent(current['selected']['pooled_rmse'],baseline['selected']['pooled_rmse']),
                raw_process_span_wall_percent=signed_percent(wall,old),
                one_decimal_display_wall_percent=signed_percent(round(wall,1),round(old,1)),
                raw_wall_seconds=wall,baseline_raw_wall_seconds=old,
                wall_definition='COMMON_ACTIVE_PROCESS_SPAN_FIELD;includes_LLM;not_CPU;separate_total_end_to_end_if_available',
                true_end_to_end=current['costs'].get('time_decomposition',{}).get('total_end_to_end_wall_seconds','UNKNOWN')))
        paths=list((source/'decisions'/task).glob('*/REQUEST.json'));qs=[read(p) for p in paths]
        ids={q['request_id']:q['payload']['budget']['evaluated'] for q in qs}
        for q in sorted(qs,key=lambda q:q['payload']['budget']['evaluated']):
            n=q['payload']['budget']['evaluated'];prefix=current['candidates'][:n]
            # The pending request's own response cost is future information.
            calls=[c['wall_seconds'] for c in current['costs']['llm']['calls'] if any(rid in c['path'] and pos<n for rid,pos in ids.items())]
            estimate=forecast(prefix,calls) # Raw fit/checkpoint ledgers were not exported: keep them UNKNOWN.
            summary=clone(q['payload']['stop_assessment']);summary['continuation_cost']=estimate;summary['search_progress']=progress(prefix)
            legacy={k:summary.pop(k) for k in ('estimated_next_candidate_seconds','estimated_next_batch_seconds','estimated_full_remaining_fit_seconds') if k in summary}
            summary['continuation_test_required']=plateau(summary)
            before=prefix[-1]['elapsed_seconds'] if prefix else None;last=current['candidates'][-1]['elapsed_seconds']
            replays.append(dict(task=task,K=n,request_sha=q['request_sha256'],assessment=summary,
                transport_cost_observations_before_request=calls,
                legacy_evaluation_only_estimate=legacy,
                actual_future_remaining_candidate_elapsed_seconds=last-before if before is not None else None,
                actual_future_best_gain=max(0.,min(c['pooled_rmse'] for c in prefix if c['status']=='VALID')-min(c['pooled_rmse'] for c in current['candidates'] if c['status']=='VALID')) if prefix else None,
                future_used_by_forecast_or_decision=False,
                missing_raw_fit_checkpoint_and_generation_ledgers=True,
                hypothetical_LLM_action='UNKNOWN;NO_NEW_LLM_OR_TRAINING'))
    result=dict(comparisons=comparisons,prefix_replay=replays,inputs={str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*.json')) if p.is_file()},
        real_fits=0,LLM_calls=0,holdout_reads=0,claim='Decision opportunities/cost evidence only, no new search or performance.')
    write(target/'CONTINUATION_REPLAY.json',result)
    lines=['# V2.8.1 相对变化修正版（仅只读重算）','',
        '|任务|参考版本|RMSE变化|wall变化（展示一位小数口径）|wall变化（原始秒数）|',
        '|---|---|---:|---:|---:|']
    for row in comparisons:
        lines.append('|%s|%s|%+.2f%%|%+.2f%%|%+.4f%%|' % (row['task'],row['baseline'],row['RMSE_percent'],row['one_decimal_display_wall_percent'],row['raw_process_span_wall_percent']))
    lines+=['','公式统一为100×(当前−参考)/参考；负数表示下降。展示口径先把两个wall秒数四舍五入为一位小数。原始秒数及未舍入百分比保留在JSON。',
        'wall比较使用各版本共有的active_process_wall_seconds，包含LLM等待，不是CPU时间；有记录的total_end_to_end_wall_seconds另列，不与缺少该字段的旧记录拼成同口径百分比。',
        'Tecator K20后的83.744751秒是事后候选时间差，仅用来核查旧估算。前缀预测排除了当前请求及未来请求的传输耗时。由于未导出原始fit/checkpoint/候选生成计时，缺失部分明确UNKNOWN。',
        '新机制不自动停止或切换模型；停滞时继续需要真实LLM提交新的可检验小实验与成本价值说明。没有新模型成绩或泛化结论。']
    (target/'REPORT_CORRECTED.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evidence',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.evidence,a.out);print('ZERO_FIT_CONTINUATION_REPLAY_COMPLETE')
