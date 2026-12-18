"""Rebuild quantitative figures from original archives; no estimator/LLM calls.

Contract: quantitative grid; descriptive development evidence, no universal
Agent superiority claim. Paired mechanism effects can reverse by task. Each task
retains native units. Mean/SD are across archived folds, not independent CIs.
Source rows and exclusions are recorded; all source observations are retained.
"""
import argparse,json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT,write,sha
from .history import table,metrics,verify_predictions,members,FILES,REF
COLORS=['#277d70','#80709c','#aeb8bf','#c29558','#587c9b']
def clean(ax):ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
def generate(out):
 out.mkdir(parents=True,exist_ok=False)
 plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False})
 source={k:dict(file=v,sha256=sha(REF/v)) for k,v in FILES.items()};exports=[]
 def save(fig,name,caption,refs):
  fig.savefig(out/(name+'.svg'),facecolor='white')
  fig.savefig(out/(name+'.pdf'),facecolor='white')
  fig.savefig(out/(name+'.png'),dpi=600,facecolor='white')
  plt.close(fig);exports.append(dict(name=name,caption=caption,source_members=refs,formats=['SVG','PDF','PNG'],status='REPLAY_RECONSTRUCTED',inference='DESCRIPTIVE_DEVELOPMENT_NOT_PRISTINE_BLIND_VALIDATION'))
 per=table('paper','tables/fig1_per_fold.csv');summary=table('paper','tables/fig1_task_summary.csv');tasks=sorted({r['task'] for r in per})
 for task in tasks:
  rows=[r for r in per if r['task']==task];sr=[r for r in summary if r['task']==task];arms=[r['arm'] for r in sr];labels=[];fig,ax=plt.subplots(figsize=(7.2,4.4));fig.subplots_adjust(left=.32,right=.96,bottom=.19,top=.87)
  for i,arm in enumerate(arms):
   vals=np.array([float(r['rmse']) for r in rows if r['arm']==arm]);color=COLORS[0] if arm=='AGENT_FROZEN' else '#a7b0b9';aggregate=next(r for r in sr if r['arm']==arm)
   mean=float(vals.mean()) if len(vals) else float(aggregate['mean_rmse']);sd=float(vals.std(ddof=1)) if len(vals)>1 else float(aggregate['sd_rmse']) if aggregate['sd_rmse'] else None
   ax.errorbar(mean,i,xerr=sd,fmt='o' if len(vals) else 'D',mfc=color if len(vals) else 'white',color=color,capsize=2,markersize=4)
   if len(vals):ax.scatter(vals,np.full(len(vals),i)+np.linspace(-.1,.1,len(vals)),s=8,color=color,alpha=.7)
   labels.append(arm.replace('_',' ')+(' *' if not len(vals) else ''))
  ax.set_yticks(range(len(arms)));ax.set_yticklabels(labels);ax.invert_yaxis();ax.set_xlabel('OUTER RMSE · '+rows[0]['unit']);ax.set_title(task+' · archived methods (versions retained)');clean(ax)
  fig.text(.32,.035,'Dots: available folds. Whiskers: SD where provided.\n* Reported aggregate only; unknown SD is not zero or fabricated.\nHistorical catalogues/costs may differ; no cross-task pooling.',fontsize=7)
  save(fig,'performance_'+task,'Mean ± sample SD when fold rows exist; otherwise source-reported aggregate (hollow diamond, *). All archived methods retained, including strong standalone ML/DL. No significance test or guaranteed matched training cost.',['paper:tables/fig1_per_fold.csv','paper:tables/fig1_task_summary.csv'])
 ab=table('fixed','THREE_ARM_PAIRED.csv')
 for prefix,name in [('tec','Tecator'),('ossl','OSSL')]:
  rows=[r for r in ab if r['cell'].startswith(prefix)];fig,ax=plt.subplots(figsize=(6,3.8));fig.subplots_adjust(left=.17,right=.96,bottom=.23,top=.86)
  cols=['full_outer_RMSE','no_feedback_outer_RMSE','fixed_outer_RMSE']
  for i,r in enumerate(rows):ax.plot(range(3),[float(r[c]) for c in cols],'-o',label='fold '+r['fold'],color=COLORS[i],markersize=4,linewidth=1)
  ax.set_xticks(range(3));ax.set_xticklabels(['Full Agent','No feedback','Fixed quota']);ax.set_ylabel('OUTER RMSE · '+rows[0]['unit']);ax.set_title(name+' · same-fold mechanism ablation');ax.legend(loc='upper left',bbox_to_anchor=(0,-.16),ncol=3,fontsize=7);clean(ax)
  save(fig,'ablation_'+name,'Connected lines join the same frozen evaluation samples; two Tecator and three OSSL development folds. Effects are mixed; no p-value claim.',['fixed:THREE_ARM_PAIRED.csv'])
 curves=table('paper','tables/fig3_budget_curves.csv')
 for group in sorted({r['dataset'] for r in curves}):
  rows=[r for r in curves if r['dataset']==group];fig,ax=plt.subplots(figsize=(6,3.8));fig.subplots_adjust(left=.17,right=.96,bottom=.30,top=.87)
  for i,rid in enumerate(dict.fromkeys(r['run_id'] for r in rows)):
   rr=[r for r in rows if r['run_id']==rid];rr.sort(key=lambda r:int(r['k']));vals=[float(r['best_inner_rmse']) for r in rr]
   if any(b>a+1e-10 for a,b in zip(vals,vals[1:])):raise ValueError('BEST_INNER_CURVE_NOT_MONOTONE')
   arm='No feedback' if 'nofb' in rid else 'Full';fold=rr[0]['fold']
   ax.step([int(r['k']) for r in rr],vals,where='post',label=arm+' f'+fold,color=COLORS[int(fold)%len(COLORS)],linestyle='--' if arm=='No feedback' else '-',linewidth=1,alpha=.8)
  ax.set_xlabel('Completed candidates (not elapsed time)');ax.set_ylabel('Best measured INNER RMSE');ax.set_title(group.replace('_',' ')+' · training-side search');clean(ax)
  handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.53,.01),ncol=3,fontsize=6.5)
  save(fig,'convergence_'+group,'All archived run curves in this task; no future candidate interpolation. Each step is a completed candidate. Full and no-feedback run IDs remain distinct in source data.',['paper:tables/fig3_budget_curves.csv'])
 cost=table('paper','tables/fig4_cost_vs_performance.csv')
 for group in sorted({r['dataset'] for r in cost}):
  rows=[r for r in cost if r['dataset']==group];fig,axes=plt.subplots(1,3,figsize=(7.2,3.2));fig.subplots_adjust(left=.09,right=.98,bottom=.27,top=.8,wspace=.48)
  for ax,(field,label) in zip(axes,[('fits','INNER fits'),('llm_calls','LLM transports'),('wall_s','Reported wall (s)')]):
   valid=[r for r in rows if r[field] not in ('','UNKNOWN')]
   for r in valid:ax.scatter(float(r[field]),float(r['outer_rmse']),s=17,color=COLORS[0] if 'nofb' not in r['run_id'] else COLORS[1],alpha=.7)
   ax.set_xlabel(label);clean(ax)
  axes[0].set_ylabel('OUTER RMSE');fig.suptitle(group.replace('_',' ')+' · observed cost/performance',fontsize=9)
  from matplotlib.lines import Line2D
  fig.legend([Line2D([],[],marker='o',linestyle='',color=COLORS[0]),Line2D([],[],marker='o',linestyle='',color=COLORS[1])],['Full Agent','No feedback'],loc='lower center',ncol=2,fontsize=7)
  save(fig,'cost_'+group,'Only observable archived measurements. Missing cost values omitted only from corresponding cost coordinate; source remains complete. Provider tokens/fees UNKNOWN. Wall scopes/concurrency can differ.',['paper:tables/fig4_cost_vs_performance.csv'])
 preds=verify_predictions()
 for task in tasks:
  matches=[n for n in members('paper') if n.startswith('fig5_predictions/'+task+'_f') and n.endswith('.csv')]
  rows=[r for n in matches for r in table('paper',n) if 'nofb' not in n]
  if not rows:continue
  fig,axes=plt.subplots(1,2,figsize=(7.2,3.5));fig.subplots_adjust(left=.1,right=.97,bottom=.2,top=.85,wspace=.32)
  y=np.array([float(r['y_true']) for r in rows]);p=np.array([float(r['y_pred']) for r in rows]);a,b=min(y.min(),p.min()),max(y.max(),p.max())
  axes[0].scatter(y,p,s=6,alpha=.3,color=COLORS[0],rasterized=True);axes[0].plot([a,b],[a,b],color='#9ca6b1',linewidth=.8)
  axes[0].set_xlabel('Reference value');axes[0].set_ylabel('OUTER prediction');axes[0].set_title('Frozen full Agent')
  axes[1].scatter(y,p-y,s=6,alpha=.3,color=COLORS[0],rasterized=True);axes[1].axhline(0,color='#9ca6b1',linewidth=.8);axes[1].set_xlabel('Reference value');axes[1].set_ylabel('Prediction − reference');axes[1].set_title('Residuals · '+task)
  for ax in axes:clean(ax)
  save(fig,'predictions_'+task,'All frozen full-Agent out-of-fold observations; same physical sample IDs can recur across Corn tasks and are never pooled between tasks. No artificial points.',['paper:'+n for n in matches if 'nofb' not in n])
 for rid in ['frz_tec_f1','ossl_f0_comb_001']:
  rows=[r for r in table('paper','tables/agent_decisions.csv') if r['run_id']==rid];rows.sort(key=lambda r:int(r['decision']))
  fig,ax=plt.subplots(figsize=(7.2,3.2));fig.subplots_adjust(left=.13,right=.96,bottom=.2,top=.83)
  x=np.arange(len(rows));ax.step(x,[float(r['best_inner_so_far']) if r['best_inner_so_far'] else np.nan for r in rows],where='post',color=COLORS[0],marker='o')
  ax.set_xticks(x);ax.set_xticklabels([r['decision'] for r in rows]);ax.set_xlabel('Archived LLM decision index');ax.set_ylabel('Best INNER after linked execution');ax.set_title(rid+' · decision/feedback timeline');clean(ax)
  save(fig,'trace_'+rid,'Original decision CSV summaries with linked execution best; decision-time versus post-batch measurement must not be conflated. RAW text shown only when archived.',['paper:tables/agent_decisions.csv','fixed:TRACE_INDEX.json'])
 fig,ax=plt.subplots(figsize=(7.2,3.2));fig.subplots_adjust(left=.04,right=.96,bottom=.1,top=.9);ax.set_axis_off()
 boxes=[(.02,.6,'Upload / inspect\nX, y, IDs, groups, axis'),(.37,.6,'Real LLM plan\nNative REQUEST → RAW'),(.72,.6,'Registered tools\nBO / Sobol / fold-local fit'),(.72,.12,'Measured INNER\nReceipts, Guard, checkpoint'),(.37,.12,'Evidence feedback\nRevise / continue / stop'),(.02,.12,'Seal / refit / report\nNo final-test feedback')]
 for x,y,t in boxes:ax.text(x+.12,y+.12,t,ha='center',va='center',fontsize=8,bbox=dict(boxstyle='round,pad=.6',facecolor='#edf4f2',edgecolor='#a6beb8'))
 for a,b in [((.27,.72),(.35,.72)),((.62,.72),(.70,.72)),((.84,.51),(.84,.42)),((.71,.24),(.63,.24)),((.35,.24),(.27,.24))]:ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#657d77'))
 save(fig,'workflow_architecture','Implementation schematic, not performance evidence. REPLAY is a separate read-only archive path. Final holdout is not accessible to the search workflow.',['webapp/native.py','engine/study_runtime/controlled_bridge.py'])
 write(out/'FIGURE_INDEX.json',dict(schema='REPLAY_FIGURE_SOURCE_INDEX_V1',archives=source,figures=exports,prediction_checks=preds,
  exclusions='No source observations deleted. Unobserved cost coordinates not plotted; exact missingness retained in CSV.',qa='RUN_RENDERED_AUDITS_BEFORE_SUBMISSION'))
 (out/'CAPTIONS.md').write_text('\n\n'.join('## '+e['name']+'\n'+e['caption']+'\nSource: '+', '.join(e['source_members']) for e in exports),encoding='utf-8')
 for archive,member in [('paper','tables/fig1_per_fold.csv'),('paper','tables/fig3_budget_curves.csv'),('paper','tables/fig4_cost_vs_performance.csv'),('fixed','THREE_ARM_PAIRED.csv')]:
  from .history import raw
  (out/(archive+'_'+member.rsplit('/',1)[-1])).write_bytes(raw(archive,member))
 return dict(figures=len(exports),formats=['SVG','PDF','PNG'],new_fits=0,new_llm_calls=0)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',default=str(ROOT/'paper_figures'));a=p.parse_args();print(generate(__import__('pathlib').Path(a.out)))
