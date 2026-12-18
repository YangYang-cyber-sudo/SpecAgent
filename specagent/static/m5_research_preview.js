'use strict';
$('m5ResearchPreview').onclick=async()=>{
 const f=$('autoFile').files[0],button=$('m5ResearchPreview');
 if(!f||busy)return;
 if(!$('autoResearchConsent').checked){notice('请确认数据使用权限。');return;}
 busy=true;button.disabled=true;
 try{
  const r=await api('/api/m5/research-preview',{content_base64:bytes64(new Uint8Array(await f.arrayBuffer()))});
  $('autoDialog').close();$('runTitle').textContent='M5 水分研究预览';$('runSubtitle').textContent=r.run_id;
  const value=r.prediction===null?'ABSTAIN':esc(r.prediction)+'%';
  $('summary').innerHTML=`<div class="callout info"><strong>${esc(r.status)}</strong><p>Moisture estimate: ${value}</p><p>Basis: DRY_BASIS（用户指定，数据源基准未独立核实）；未做基准转换。</p><p>${esc(r.reason||'仅研究预览；不构成独立盲测或部署验证。')}</p><p>模型真实调用：${esc(r.model_predict_called)}；拟合：0；标签读取：0。</p><button id="m5previewReport">下载报告</button></div><div id="m5previewPlots"></div>`;
  const base='/api/m5/research-preview/'+encodeURIComponent(r.run_id)+'/artifact?name=';
  $('m5previewReport').onclick=()=>download(base+'REPORT.md','REPORT.md').catch(notice);
  if(r.status==='RESEARCH_PREVIEW_UNVALIDATED')for(const name of ['raw_spectrum.png','sg0_spectrum.png','standardized_coefficients.png']){
   const response=await fetch(base+name,{headers:{'X-App-Token':token}});
   if(response.ok){const img=document.createElement('img');img.alt=name;img.style.maxWidth='100%';img.src=URL.createObjectURL(await response.blob());$('m5previewPlots').appendChild(img)}
  }
  $('traceContent').textContent='研究预览由真实模型代码执行；不是 LLM 调用。\n'+JSON.stringify(r,null,2);
 }catch(err){$('autoMessage').textContent=err.message;notice(err)}finally{busy=false;button.disabled=false}
};
