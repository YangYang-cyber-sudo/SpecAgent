'use strict';
// Real data/receipts only; no estimated concentrations or fabricated chat.
function cornBandPlot(meta,lib){
 const p=meta?.diagnostic?.preview;if(!p)return '';
 const xs=p.axis,ys=p.spectra.flat(),lo=Math.min(...ys),hi=Math.max(...ys),x=v=>8+500*(v-xs[0])/(xs.at(-1)-xs[0]);
 const native=!!meta.corn.verified_axis_binding;
 const bands=native?lib.bands.map(b=>b.intervals_nm.map(([a,z])=>{a=Math.max(a,xs[0]);z=Math.min(z,xs.at(-1));return a<z?`<rect role="button" tabindex="0" data-band="${esc(b.band_id)}" x="${x(a)}" y="8" width="${x(z)-x(a)}" height="123" fill="#0d9488" opacity=".13"><title>${esc(b.target+' · '+b.band_id+' · hypothesis region')}</title></rect>`:''}).join('')).join(''):'';
 return `<svg class="spectrum-plot" viewBox="0 0 520 145" role="img" aria-label="真实光谱与宽波段假设">${bands}${p.spectra.map(r=>`<polyline stroke="#173a62" points="${r.map((y,i)=>[x(xs[i]),130-118*(y-lo)/(hi-lo||1)].join(',')).join(' ')}"/>`).join('')}${native?`<text x="8" y="143" font-size="10">${xs[0]} nm</text><text x="450" y="143" font-size="10">${xs.at(-1)} nm</text>`:''}</svg><p class="muted">仅显示前${p.shown_samples}条真实谱线；横轴${esc(meta.diagnostic.axis_unit)}。${native?'阴影是预注册的宽区域假设，不是已识别的成分峰。':'谱轴来源未独立核验：文献波段仅为待验证假设；可使用预设通道索引统计消融，不作nm化学归属。'}</p>`;
}
async function renderCornCurrent(c){
 return renderCornStory(c);
 refs=[];const science=c.science,meta=datasets.find(d=>d.dataset_id===c.info.dataset_id),cs=c.counts;
 $('runTitle').textContent='Corn · 主动科学研究';$('runSubtitle').textContent=c.run_id;
 $('modeBadge').className='badge live';$('modeBadge').textContent='LIVE · '+science.mode;
 $('summary').innerHTML=`<div class="callout info"><strong>${esc(c.status.state)}</strong> · 探索性INNER三折，非独立泛化成绩。无最终refit、无holdout。<p>已尝试候选 ${cs.attempted_candidates}/4 · 实际estimator fits ${cs.estimator_invocations}/12 · LLM传输 ${cs.llm_transport_attempts} · tokens/费用 UNKNOWN</p><button id="startRun" class="primary">启动 / 已知边界续跑</button><button id="pauseRun">边界暂停</button><button id="refreshRun">刷新</button>${c.report?['json','md','html'].map(ext=>`<button data-save="${c.report.schema==='CORN_BLOCKED_PARTIAL_REPORT_V1'?'PARTIAL_REPORT':'REPORT'}.${ext}">下载${c.status.state==='BLOCKED'?'部分':'完整'}报告 ${ext.toUpperCase()}</button>`).join(''):''}</div>`;
 let chat=msg('user','研究目标',c.info.goal);
 chat+=msg('tool','数据诊断',meta?`${meta.diagnostic.n_samples}样本 × ${meta.diagnostic.channels}通道；可用参考值：${Object.keys(meta.corn.targets).join(', ')||'无标签'}。未知干湿基准，数值保持原生尺度。`:'数据诊断暂不可用');
 function decisionMessage(d){
  let result=msg(science.mode==='FIXED_TOOLS'?'tool':'llm',science.mode==='FIXED_TOOLS'?'固定规则 · 非LLM':'真实LLM科学假设 · 待验证',d.hypothesis+'\n'+d.rationale+'\n预期：'+d.expected_effect+'\n证伪：'+d.falsification,jsonButton(d,'合法计划 / 证据引用'),d.citations.length?'LLM文本是解释或推断，不是Python测量值。':'未提供可核验的引用；这只是待验证的推断。');
  if(d.review.state!=='NOT_YET_TESTED')result+=msg('llm','对已有实验的反馈修订',d.review.state+' · '+d.review.reason,jsonButton(d.review,'被引用的真实收据'),'此处为LLM判断，非独立证据或因果证明。');
  return result;
 }
 function recordMessage(r){
  const metrics=r.inner_metrics;
  const base='science/evaluations/'+r.receipt_id+'/';
  const links=refButton({path:base+'receipt.json'},'原始收据')+(r.status==='VALID'?refButton({path:base+'inner_predictions.json'},'逐样本OOF')+refButton({path:base+'inner_fold_results.json'},'三折成员、预处理与遮蔽均值'):'');
  return msg('tool',`${r.target} · ${r.ablation?'遮蔽谱':'完整谱'} · ${r.status}`,metrics?`INNER RMSE ${fmt(metrics.RMSE)} · MAE ${fmt(metrics.MAE)} · R² ${fmt(metrics.R2)}\n模型 ${r.candidate.model} / ${r.candidate.preprocessing}`:'未完成，不能产生完整分数。',jsonButton(r,'真实候选 / 单目标收据')+'<div class="evidence-links">'+links+'</div>','仅在同一目标与相同划分内比较；不跨成分排名原始RMSE。');
 }
 const decisions=new Set(),records=new Set(),pairs=new Set();
 for(const e of c.events){
  if(['VALIDATED_DECISION','FIXED_DECISION'].includes(e.type)&&e.decision){chat+=decisionMessage(e.decision);decisions.add(e.decision.request_id)}
  if(e.type==='TOOL_RESULT'&&e.record){chat+=recordMessage(e.record);records.add(e.record.receipt_id)}
  if(e.type==='HYPOTHESIS_FEEDBACK'&&e.result?.effect){const p=science.pairs.find(x=>x.request_id===e.result.request_id);if(p){chat+=msg('tool','Python配对验证 · '+p.target,p.effect.status+'\n'+p.effect.interpretation,jsonButton(p,'三折配对差异 / 稳定性')+'<div class="evidence-links">'+refButton({path:'science/pairs/'+p.request_id+'.json'},'配对原始收据')+'</div>','局部预测依赖不等于化学特异性或因果证明。');pairs.add(p.request_id)}}
  if(e.type==='USER_MESSAGE')chat+=msg('user','后续请求（仅供下一个新决策参考）',e.summary);
  if(e.type==='ERROR'||e.type==='PAUSED')chat+=msg('tool',e.type,e.summary,jsonButton(e,'失败/暂停原始记录'));
 }
 for(const d of science.decisions)if(!decisions.has(d.request_id))chat+=decisionMessage(d);
 for(const r of c.records)if(!records.has(r.receipt_id))chat+=recordMessage(r);
 for(const p of science.pairs)if(!pairs.has(p.request_id))chat+=msg('tool','Python配对验证 · '+p.target,p.effect.status+'\n'+p.effect.interpretation,jsonButton(p,'三折配对差异 / 稳定性'),'事件顺序未完整记录时，以原始收据为准。');
 if(c.report)chat+=msg('tool',c.status.state==='BLOCKED'?'阻塞状态 · 部分报告':'科研报告已保存',(c.report.stop_reason||c.report.failure?.reason||'UNKNOWN')+'。独立泛化、证据正确率及无依据论断率尚需独立评审，当前为UNKNOWN。');
 const messages=await api(`/api/conversations/${c.run_id}/messages`);if(selectedId!==c.run_id)return;chatCount=messages.length;
 for(const m of messages)chat+=msg(m.type==='USER_QUESTION'?'user':m.type==='LLM_EVIDENCE_ANSWER'?'llm':'system',m.type,m.summary,m.answer?jsonButton(m.answer,'问答引用与不确定性'):'','只读问答不属于训练；实验修改仅影响后续新REQUEST。');
 $('chat').innerHTML=chat;
 let trace=meta?`<section class="timeline-node"><h3>真实谱线与假设区间</h3>${cornBandPlot(meta,science.literature)}${jsonButton(meta.corn,'谱轴 / 标签 / 实体来源')}</section>`:'';
 trace+=`<section class="timeline-node"><h3>文献证据库检索</h3><p>已核验的本地索引，不冒充在线文献检索。</p>${science.literature.sources.map(s=>`<p><a href="${esc(s.url)}" target="_blank" rel="noreferrer">${esc(s.source_id)} ↗</a><br>${esc(s.title)}</p>${jsonButton(s,'来源、位置与适用限制')}`).join('')}</section>`;
 for(const r of c.requests)trace+=`<section class="timeline-node planning"><h3>REQUEST / RAW / DECISION / RESULT</h3><p>${esc(r.request_id.slice(0,16))}</p><div class="evidence-links">${r.artifacts.map(f=>refButton(f,f.path.split('/').pop())).join('')}</div><p>没有RAW时表示尚未完成真实LLM调用，固定规则没有LLM RAW。</p></section>`;
 trace+=`<section class="timeline-node"><h3>状态与预算</h3>${jsonButton(cs,'实际账本')}${cs.inner_fit_attempts?refButton({path:'science/fit_ledger.jsonl'},'真实fit事件账本'):''}${c.report?jsonButton(c.report,'完整科研报告'):''}</section>`;
 $('traceContent').innerHTML=trace;bindRefs($('chat'));bindRefs($('traceContent'));$('traceContent').querySelectorAll('[data-corn-file]').forEach(b=>b.onclick=()=>download('/api/corn/figures?set='+encodeURIComponent(b.dataset.cornSet)+'&file='+encodeURIComponent(b.dataset.cornFile),b.dataset.cornFile).catch(notice));
 $('refreshRun').onclick=()=>selectSession(selectedId).catch(notice);
 $('startRun').disabled=!['CREATED','PAUSED','BLOCKED','FAILED'].includes(c.status.state);
 $('startRun').onclick=()=>{if(confirm('授权本次真实运行？仅在固定4候选/12 fits及原生Headless上限内执行；失败/未知状态不会自动重训。'))action('start')};
 $('pauseRun').onclick=()=>action('cancel');
 $('summary').querySelectorAll('[data-save]').forEach(b=>b.onclick=()=>download(artifactURL({path:b.dataset.save}),b.dataset.save).catch(notice));
 $('operation').disabled=false;updateComposer();
}
document.addEventListener('DOMContentLoaded',()=>{
 $('cornOpen').onclick=()=>$('cornDialog').showModal();
 $('cornForm').onsubmit=async e=>{
  e.preventDefault();const button=$('cornCreate');if(button.disabled)return;button.disabled=true;
  try{
   const file=$('cornFile').files[0];if(!file)throw Error('请先选择合法development文件');
   $('cornUploadStatus').textContent='正在校验真实数据；未调用LLM或训练。';
   const mapping={owner:$('cornOwner').value,id:$('cornId').value,physical_id:$('cornPhysical').value||null,instrument:$('cornInstrument').value,
    axis_unit:$('cornUnit').value,axis_origin:$('cornAxisOrigin').value,axis_evidence:$('cornEvidence').value||null,entity_evidence:$('cornEvidence').value||null,
    delimiter:file.name.toLowerCase().endsWith('.tsv')?'\t':','};
   const d=await api('/api/corn/datasets',{content_base64:bytes64(new Uint8Array(await file.arrayBuffer())),mapping,development_only_confirmed:true});
   $('cornUploadStatus').textContent=JSON.stringify({dataset_id:d.dataset_id,diagnostic:d.diagnostic,corn:d.corn},null,2);
   const mode=$('cornMode').value;
   const r=mode.startsWith('FULL_MULTI_AGENT')?await api('/api/corn/multi-agent/runs',{dataset_id:d.dataset_id,goal:$('cornGoal').value,seed:42,authorize_real_llm:true,development_only_confirmed:true,sealed_p01_replay:mode==='FULL_MULTI_AGENT_P01',research_preview:mode==='FULL_MULTI_AGENT_PREVIEW',m5_candidate:mode==='FULL_MULTI_AGENT_PREVIEW'&&d.corn.instruments.length===1&&d.corn.instruments[0]==='M5'}):await api('/api/corn/runs',{dataset_id:d.dataset_id,goal:$('cornGoal').value,science_mode:mode,seed:42});
   await refreshList();await selectSession(r.run_id);$('cornDialog').close();
  }catch(error){$('cornUploadStatus').textContent=error.message;notice(error)}finally{button.disabled=false}
 };
});


// Read-only projection; raw event records and original files remain unchanged.
async function renderCornStory(c){
 refs=[];const replay=c.mode==='REPLAY',story=c.research_story,meta=c.dataset_snapshot||datasets.find(d=>d.dataset_id===c.info.dataset_id),cs=c.counts;
 const ref=path=>replay?{path,archive:'corn_v11',member:'run_v11/'+path}:{path};
 $('runTitle').textContent='近红外研究 · Corn';$('runSubtitle').textContent=c.run_id;
 $('modeBadge').className='badge '+(replay?'replay':'live');$('modeBadge').textContent=replay?'REPLAY · 只读真实记录':'LIVE · '+c.science.mode;
 const ax=meta?.diagnostic?.preview?.axis, axis=meta?.corn?.verified_axis_binding&&ax?`${ax[0]}–${ax.at(-1)} nm（已绑定）`:'谱轴来源待核验';
 const reportPrefix=c.report?.schema==='CORN_BLOCKED_PARTIAL_REPORT_V1'?'PARTIAL_REPORT':'REPORT';
 $('summary').innerHTML=`<div class="callout info"><strong>${esc(c.status.state)}</strong> · ${esc(axis)} · INNER 三折（非独立泛化）<p>${c.multi_agent_report?.inference_counts?`研究候选推理 ${c.multi_agent_report.inference_counts.completed}/${c.multi_agent_report.inference_counts.total} · `:''}科研实验候选 ${cs.attempted_candidates}/4 · fits ${cs.estimator_invocations}/12 · LLM ${cs.llm_transport_attempts} · tokens UNKNOWN</p>${replay?'只读历史记录：不会调用模型或重复训练。':'<button id="startRun" class="primary">启动 / 合法恢复</button><button id="pauseRun">边界暂停</button>'}<button id="refreshRun">刷新</button>${c.report?['json','md','html'].map(x=>`<button data-save="${reportPrefix}.${x}">下载${c.status.state==='BLOCKED'?'部分':'完整'}报告 ${x.toUpperCase()}</button>`).join(''):''}</div>`;
 let html=msg('user','研究目标',c.info.goal||'未记录研究目标');
 if(meta)html+=msg('tool','数据检查',`${meta.diagnostic.n_samples} 样本 × ${meta.diagnostic.channels} 通道；${axis}。标签存在与单位以数据诊断为准。`,jsonButton(meta,'数据来源与诊断'));
 const excerpt=t=>{t=String(t||'未记录');const first=t.split(/(?<=[。！？.!?])\s+/)[0];return first.length>180?first.slice(0,180)+'…':first};
 story.steps.forEach((step,i)=>{
  let detail=`研究目标（原文摘录）：${excerpt(step.goal)}\n采取原因（原文摘录）：${excerpt(step.reason)}\n实际动作：${step.action||step.execution} · ${step.target||'未指定'}`;
  for(const r of step.measurements||[])detail+=`\n${r.ablation?'通道/区间遮蔽':'完整谱'}${r.story_reused?'（复用已有收据，未重复拟合）':''} · ${r.candidate?.model} + ${r.candidate?.preprocessing}：${r.inner_metrics?'INNER RMSE '+fmt(r.inner_metrics.RMSE,6):'未获得完整指标'}`;
  if(step.review?.reason)detail+=`\n当时反馈判断：${step.review.state} · ${excerpt(step.review.reason)}`;
  detail+=`\n执行状态：${step.result_status||step.execution}；下一步：${step.next_action}`;
  const full=`<details><summary>展开未经改写的完整目标、理由与反馈</summary><div class="message-text">${esc(step.goal)}\n${esc(step.reason)}\n${esc(step.review?.reason||'未记录')}</div></details>`;
  html+=msg('tool',`步骤 ${i+1} · ${step.execution==='EXECUTED'?'真实实验':'未执行实验'}`,detail,full+(step.evidence||[]).map(x=>refButton(x,x.path.split('/').pop())).join(''));
 });
 const best=Object.entries(story.best_by_target).map(([target,r])=>`${target}：${r.candidate.model} + ${r.candidate.preprocessing}，INNER RMSE ${fmt(r.inner_metrics.RMSE,6)}，MAE ${fmt(r.inner_metrics.MAE,6)}，R² ${fmt(r.inner_metrics.R2,6)}`).join('\n')||'没有已完成的完整谱候选。';
 html+=msg('system','当前研究结论',`${best}\n结束动作：${story.stop_reason}。结果仅限当前训练侧 INNER；未证明全局最优，也不是独立评价。\n最终可推理模型：${story.final_model}。`,jsonButton(story,'研究步骤与证据索引'));
 $('chat').innerHTML=html;
 let trace=meta?`<section class="timeline-node"><h3>真实光谱与候选波段</h3>${interactiveCornBands(meta,c)}</section>`:'';
 trace+=`<section class="timeline-node"><h3>证据边界</h3><p>文献区间是科学假设；通道消融是局部统计贡献，不证明化学归属。不同目标不能直接比较原始 RMSE。</p>${jsonButton(c.science.pairs,'真实配对收据')}</section>`;
 if(c.records?.some(r=>r.status==='VALID')&&(replay||['COMPLETE','BLOCKED','PILOT_INNER_COMPLETE'].includes(c.status.state))){try{const a=await api('/api/corn/figures',{run_id:c.run_id,archive:replay});trace+=`<section class="timeline-node"><h3>真实 INNER 验证与消融图</h3><p>已测候选与配对折；不是当前新样本的预测，也不证明化学归属。</p>${a.records.flatMap(x=>x.figures).concat(a.pairs.map(x=>x.figure)).map(n=>`<p>${esc(n)} ${['png','svg','pdf'].map(ext=>`<button data-corn-set="${esc(a.figure_set)}" data-corn-file="${esc(n+'.'+ext)}">${ext.toUpperCase()}</button>`).join('')}</p>`).join('')}</section>`}catch(e){trace+=`<section class="timeline-node failed">真实收据图未生成：${esc(e.message)}</section>`}}
 if(c.multi_agent_report){const mr=c.multi_agent_report,sr=mr.sealed_training_replay;trace+=`<section class="timeline-node"><h3>六角色科研交接</h3><p>推理状态：${esc(mr.inference_status||'UNKNOWN')}；研究状态：${esc(mr.study_status||mr.stop_reason)}。正式定量结论需要已审核模型与输出范围。</p>${sr?`<p>以下是 CORN_P01 训练回放，不是新预测或独立验证；单位及输出范围未审核。</p>${sr.targets.map(t=>`<p>${esc(t.target)}：历史影子输出 ${esc(t.raw_prediction)}（UNKNOWN 单位）；${esc(t.output_screen.status)}；模型 ${esc(t.model_sha256.slice(0,16))}…</p>`).join('')}<p>已复用历史贡献图（未重新计算）。</p>${sr.targets.map(t=>['vip','standardized_coefficient','local_contribution'].map(k=>`<button data-replay-file="sealed_replay_figures/${esc(t.target)}_${k}.png">${esc(t.target)} ${esc(k)} PNG</button>`).join(' ')).join(' ')} ${jsonButton(sr.critic_checks,'查看 Critic 检查')}`:''}${mr.development_shadow?.scope==='RESEARCH_PREVIEW_UNVALIDATED'?`<p>RESEARCH_PREVIEW_UNVALIDATED；仅训练回放，单位与适用范围未知，不是独立验证或正式含量。</p>${mr.development_shadow.targets.map(t=>`<p>${esc(t.target)}：${t.status==='ABSTAIN'?'ABSTAIN · '+esc(t.reason):esc(t.raw_prediction)+' · 原始模型输出 · '+esc(t.status)}</p>`).join('')}`:''}${(mr.figures||[]).filter(f=>f.path?.startsWith('preview_contribution_figures/')).map(f=>`<button data-replay-file="${esc(f.path)}">${esc(f.target)} ${esc(f.kind)} · ${esc(f.source)}</button>`).join(' ')}${refButton({path:'MULTI_AGENT_REPORT.json'},'六角色报告')}${refButton({path:'MULTI_AGENT_TRACE.jsonl'},'角色交接原始记录')}</section>`;}
 if(c.multi_agent_report?.m5_candidate){const m=c.multi_agent_report.m5_candidate;trace+=`<section class="timeline-node"><h3>Corn M5 水分 · 研究候选</h3><p>${m.status==='RESEARCH_CANDIDATE_PREDICTION'&&m.viewer_prediction_allowed===true?`原生尺度输出 ${esc(m.prediction)} · 单位未核实 · 干湿基未知`:`ABSTAIN · ${esc(m.reason||'输入或模型证据不足')}`}</p><p>SG(11,2,0) + PLSR(20)；来源和物理表示可能未经核实，结果仅作研究预览。适用域筛查是启发式，不提供置信度或正式验证。</p><p>油脂、蛋白、淀粉：ABSTAIN · 无已核验兼容模型。化学归属：UNKNOWN。</p>${jsonButton(m.critic_review||{},'Critic 检查')}${jsonButton(m.ood||{},'适用域证据')}${refButton({path:'M5_CANDIDATE_RECEIPT.json'},'预测收据')}</section>`;}
 if(c.multi_agent_report){trace+=`<section class="timeline-node"><h3>自动光谱分析报告</h3><p>显示本次实际执行结果；没有审核证据的项目显示 UNKNOWN 或 ABSTAIN。</p>${refButton({path:'SPECAGENT_SPECTRUM_ANALYSIS_REPORT.md'},'查看自动分析报告')}</section>`;}
 if(c.multi_agent_report?.figures){const uploaded=c.multi_agent_report.figures.find(f=>f.kind==='UPLOADED_SPECTRA');if(uploaded?.files?.length)trace+=`<section class="timeline-node"><h3>当前上传光谱</h3><p>原始数据，非化验标签。</p>${uploaded.files.map(path=>`<button data-replay-file="${esc(path)}">${esc(path.split('/').pop())}</button>`).join(' ')}</section>`;}
 if(c.multi_agent_report?.historical_oof_figures){const hist=c.multi_agent_report.historical_oof_figures;trace+=`<section class="timeline-node"><h3>历史 Córdoba 评价图</h3><p>历史开发集 OOF；不是本次样本的实测值，也不一定是当前调用模型的验证结果。${esc(hist.status)}</p>${(hist.files||[]).map(f=>`<button data-replay-file="${esc(f.path)}">${esc(f.path)}</button>`).join(' ')}</section>`;}
 if(c.multi_agent_report?.cordoba_preview?.length){const mr=c.multi_agent_report;trace+=`<section class="timeline-node"><h3>Córdoba 研究预览</h3><p>RESEARCH_PREVIEW_UNVALIDATED；谱形相似不认证来源，OOD 通过不保证准确性。停止：${esc(mr.p03_stop_status)}</p>${mr.cordoba_preview.map(t=>`<p>${esc(t.target)}：${t.status==='RESEARCH_PREVIEW_UNVALIDATED'&&t.viewer_prediction_allowed===true?`${esc(t.prediction)} · ${esc(t.unit)} · 基准 ${esc(t.basis)} · 模型 ${esc(t.model_sha256.slice(0,16))}…`:`未预测 · ${esc(t.reason||t.status)}`}</p>${jsonButton(t.critic_review||t.ood||{},'检查与适用性')}`).join('')}<p>油脂、淀粉：Córdoba 当前无适用模型；化学归属仍待确认。</p>${(mr.figures||[]).filter(f=>f.path?.startsWith('p03_contributions/')||f.path?.startsWith('p03_oof/')).map(f=>`<button data-replay-file="${esc(f.path)}">${esc(f.target)} ${esc(f.kind)} ${f.path.startsWith('p03_oof/')?'· DEVELOPMENT OOF':''}</button>`).join(' ')}</section>`;}
 trace+=`<details class="timeline-node"><summary>高级日志 · 原始 ${c.events.length} 条事件</summary>${c.requests.map(r=>`<p>${esc(r.request_id.slice(0,16))}</p>${r.artifacts.map(x=>refButton(x,x.path.split('/').pop())).join('')}`).join('')}${jsonButton(c.events,'完整真实事件')}${replay?refButton({path:'events.sqlite',archive:'corn_v11',member:'run_v11/events.sqlite'},'events.sqlite'):''}</details>`;
 $('traceContent').innerHTML=trace;bindRefs($('chat'));bindRefs($('traceContent'));$('traceContent').querySelectorAll('[data-corn-file]').forEach(b=>b.onclick=()=>download('/api/corn/figures?set='+encodeURIComponent(b.dataset.cornSet)+'&file='+encodeURIComponent(b.dataset.cornFile),b.dataset.cornFile).catch(notice));
 $('traceContent').querySelectorAll('[data-replay-file]').forEach(b=>b.onclick=()=>download(artifactURL({path:b.dataset.replayFile}),b.dataset.replayFile.split('/').pop()).catch(notice));
 $('refreshRun').onclick=()=>selectSession(selectedId).catch(notice);
 if(!replay){$('startRun').disabled=!['CREATED','PAUSED','BLOCKED','FAILED'].includes(c.status.state);$('startRun').onclick=()=>{if(confirm('授权在现有预算内真实运行？'))action('start')};$('pauseRun').onclick=()=>action('cancel')}
 $('summary').querySelectorAll('[data-save]').forEach(b=>b.onclick=()=>download(artifactURL(ref(b.dataset.save)),b.dataset.save).catch(notice));
 $('traceContent').querySelectorAll('[data-band]').forEach(b=>{b.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();b.click()}};b.onclick=()=>{const band=c.science.literature.bands.find(x=>x.band_id===b.dataset.band);const direct=c.records.filter(r=>r.ablation?.band_id===band.band_id);const indexes=c.records.filter(r=>r.ablation?.kind==='CHANNEL_INDEX');$('bandDetail').innerHTML=`<strong>${esc(band.target)} · ${esc(band.band_id)}</strong><p>文献假设：${esc(band.interpretation)}</p><p>波长区间实验：${direct.length?'有直接匹配收据':'未验证'}；通道索引实验不能替代该区间实验。化学归属未证实。</p>${jsonButton(band,'文献区间及来源')}${c.science.literature.sources.filter(x=>band.source_ids.includes(x.source_id)).map(x=>`<p><a href="${esc(x.url)}" target="_blank" rel="noreferrer">${esc(x.title)} ↗</a></p>`).join('')}${direct.concat(indexes).map(r=>refButton(ref('science/evaluations/'+r.receipt_id+'/receipt.json'),'相关收据 · '+r.receipt_id.slice(0,8))).join('')}`;bindRefs($('bandDetail'))}});
 $('operation').disabled=replay;updateComposer();$('question').disabled=replay;if(replay)$('chatForm').querySelector('button[type=submit]').disabled=true;
}
function interactiveCornBands(meta,c){
 const binding=meta.corn?.verified_axis_binding,plot=cornBandPlot(meta,c.science.literature);
 if(!binding)return plot+'<p>谱轴未独立绑定；不提供精确 nm 化学归属。</p>';
 return plot+`<div class="evidence-links">${c.science.literature.bands.map(b=>`<button data-band="${esc(b.band_id)}">${esc(b.target)} · ${esc(b.intervals_nm.map(x=>x.join('–')).join('/'))} nm</button>`).join('')}</div><div id="bandDetail" class="callout">选择候选区间，查看文献和实验状态。</div>`;
}
