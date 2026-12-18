'use strict';
// Reuses the existing upload dialog and result/trace panels.
$('autoForm').onsubmit=async e=>{
 e.preventDefault();const file=$('autoFile').files[0],button=e.submitter;
 if(!file||busy)return;
 if(!$('autoResearchConsent').checked){notice('请确认数据使用权限。');return;}
 busy=true;button.disabled=true;
 try{
  const result=await api('/api/single-agent/analyze',{content_base64:bytes64(new Uint8Array(await file.arrayBuffer())),
   axis_unit:$('autoUnit').value,representation:$('autoRepresentation').value,source:$('autoSource').value});
  $('autoDialog').close();$('runTitle').textContent='单 Agent 光谱分析';$('runSubtitle').textContent=result.run_id;
  $('summary').innerHTML=`<div class="callout info"><strong>${esc(result.inference_status)}</strong> · ${esc(result.reason||'研究候选')}<p>水分：${result.prediction===null?'ABSTAIN':esc(result.prediction)} · 单位未核实 · 基准 UNKNOWN</p><p>真实 LLM：${esc(result.llm_status)}；模型实际调用：${esc(result.model_predict_called)}；拟合：0。</p><p>模型运行环境：${esc(result.model_runtime)} ${esc(result.model_runtime_reason||'')}</p><p>化学解释：${esc(typeof result.chemistry==='string'?result.chemistry:JSON.stringify(result.chemistry))}</p><p>油脂、蛋白质、淀粉：ABSTAIN。</p><button id="singleReport">下载报告</button></div><div id="singlePlot"></div>`;
  const base='/api/single-agent/runs/'+encodeURIComponent(result.run_id)+'/artifact?name=';
  $('singleReport').onclick=()=>download(base+'REPORT.md','REPORT.md').catch(notice);
  if(result.artifacts['spectrum.png']){
   const response=await fetch(base+'spectrum.png',{headers:{'X-App-Token':token}});
   if(response.ok){const img=document.createElement('img');img.alt='上传光谱及SG0展示';img.style.maxWidth='100%';img.src=URL.createObjectURL(await response.blob());$('singlePlot').appendChild(img)}
  }
  if(result.artifacts['contribution.png']){
   const response=await fetch(base+'contribution.png',{headers:{'X-App-Token':token}});
   if(response.ok){const img=document.createElement('img');img.alt='模型局部贡献';img.style.maxWidth='100%';img.src=URL.createObjectURL(await response.blob());$('singlePlot').appendChild(img)}
  }
  $('traceContent').textContent='以下 LLM 原文仅供审计，未经独立核验，不作为预测或化学证据。\n'+JSON.stringify(result.trace,null,2);
  $('autoMessage').textContent='';
 }catch(err){$('autoMessage').textContent=err.message;notice(err)}finally{busy=false;button.disabled=false}
};
