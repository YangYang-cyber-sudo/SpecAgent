"""Six source-grounded Figure candidates. Rebuild only; no models/LLMs invoked.

Figure contract: original method schematic; six independent native-unit task
comparisons; paired ablations; search/cost boundary; true decision/execution;
actual running Web screenshot. Descriptive evidence, not a superiority claim.
"""
import argparse,csv,json,math,sys,re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from .common import ROOT,write,sha
from .history import table,raw,FILES,REF
from .evidence import archived_catalog,archived_path,view
sys.path.insert(0,str(ROOT/'tools/figure_qa'))
from audit_panel_alignment import require_matplotlib_panel_alignment

TEAL='#087e82';NAVY='#173a62';PURPLE='#7561b1';ORANGE='#bd782d';GREY='#9ca9b6'
TASKS=['Corn-M5','Corn-MP5','Corn-MP6','Tecator','Melamine','OSSL']
DISPLAY={'AGENT_FROZEN':'Full Agent','AGENT_V2.3':'Agent V2.3','BO_ONLY_V2':'BO-only V2',
 'RULE_BO_V2':'Rule + BO','SOBOL_ONLY_V21':'Sobol','AGENT_NO_FEEDBACK_V2':'No feedback',
 'CNN1D_K24':'1D-CNN K24','PLSR_K24':'PLSR K24','SVR_K24':'SVR K24','KRR_K24':'KRR K24','GPR_K24':'GPR K24'}
def clean(ax):
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False);ax.grid(axis='x',color='#edf0f3',linewidth=.5);ax.set_axisbelow(True)
def label(ax,letter):
    from matplotlib.transforms import offset_copy
    ax.text(0,1,letter,transform=offset_copy(ax.transAxes,fig=ax.figure,x=-22,y=9,units='points'),fontweight='bold',fontsize=8,ha='left',va='bottom')
def generate(out,screenshot=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,
      'axes.titlesize':8,'axes.labelsize':7,'xtick.labelsize':6,'ytick.labelsize':6,'legend.fontsize':6,
      'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False,'axes.linewidth':.65})
    index=[];captions=[]
    def save(fig,name,caption,refs):
        fig.canvas.draw()
        require_matplotlib_panel_alignment(fig,json_out=str(out/(name+'.alignment.json')),strict=True)
        fig.savefig(out/(name+'.svg'),facecolor='white')
        svg=out/(name+'.svg');svg.write_text(re.sub(r'<!DOCTYPE svg PUBLIC[^>]*>', '',svg.read_text(encoding='utf-8'),count=1),encoding='utf-8')
        fig.savefig(out/(name+'.pdf'),facecolor='white');fig.savefig(out/(name+'.png'),dpi=600,facecolor='white');plt.close(fig)
        index.append(dict(name=name,sources=refs,status='CANDIDATE_AUTHOR_SCIENTIFIC_REVIEW_REQUIRED',formats=['SVG','PDF','PNG_600DPI']))
        captions.append('## '+name+'\n'+caption+'\n\nSources: '+', '.join(refs))
    # Fig.1: Agent loop at centre, tools as callees, not a fixed Agent pipeline.
    fig,ax=plt.subplots(figsize=(7.2,3.5));fig.subplots_adjust(left=.01,right=.99,bottom=.08,top=.99);ax.set_xlim(0,100);ax.set_ylim(0,44);ax.axis('off')
    def box(x,y,w,h,title,sub,accent=False):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.3,rounding_size=.8',linewidth=.65,edgecolor='#becbd6',facecolor='#e8f4f3' if accent else '#f4f6f8'))
        ax.text(x+w/2,y+h*.67,title,ha='center',va='center',fontsize=7,color=NAVY)
        ax.text(x+w/2,y+h*.27,sub,ha='center',va='center',fontsize=6,color='#24364a')
    def arrow(a,b,feedback=False):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=.8,color=TEAL if feedback else '#6c8194',linestyle='--' if feedback else '-'))
    box(1,28,24,11,'Development data','X / y / IDs / groups / axis');box(37,28,25,11,'Scientific Agent','Reason → plan → observe',True)
    box(75,28,24,11,'Registered tools','BO / Sobol / regressors');box(75,9,24,11,'Fold-local evaluation','Train-only transforms / INNER')
    box(37,9,25,11,'Evidence and feedback','Measured receipts / uncertainty');box(1,9,24,11,'Sealed output','Refit / model / report')
    arrow((25.5,33.5),(36.3,33.5));arrow((62.5,33.5),(74.3,33.5));arrow((87,27.5),(87,20.5));arrow((74.5,14.5),(62.5,14.5));arrow((49.5,20.5),(49.5,27.5),True);arrow((36.5,14.5),(25.5,14.5))
    ax.text(31,35,'1',ha='center',fontsize=7);ax.text(68.5,35,'2',ha='center',fontsize=7);ax.text(90,23,'3',fontsize=7);ax.text(68.5,16,'4',fontsize=7);ax.text(52,24,'5',fontsize=7)
    ax.text(50,2,'REPLAY is read-only. Final holdout is not a search tool. Plans and executions have separate receipts.',ha='center',fontsize=6)
    save(fig,'Fig1_Scientific_Workflow','Fig. 1 | Evidence-grounded spectral research workflow. Development-only data feed a real LLM scientific Agent (1). The Agent calls registered optimization and modelling tools (2); Python fits transformations and models only within training folds (3), and returns measured INNER evidence (4). Feedback may lead to replanning or stopping (5). Final refit and reports are sealed separately. The diagram depicts implemented interfaces, not a performance result. No final holdout is fed back to search.',['webapp/native.py','engine/study_runtime/controlled_bridge.py'])
    per=table('paper','tables/fig1_per_fold.csv');summary=table('paper','tables/fig1_task_summary.csv')
    fig,axs=plt.subplots(3,2,figsize=(7.2,8.3));fig.subplots_adjust(left=.18,right=.98,bottom=.10,top=.94,hspace=.58,wspace=.78)
    for ax,task,letter in zip(axs.flat,TASKS,'abcdef'):
        sr=[r for r in summary if r['task']==task];arms=[r['arm'] for r in sr]
        for y,r in enumerate(sr):
            rr=[v for v in per if v['task']==task and v['arm']==r['arm']];values=np.array([float(v['rmse']) for v in rr]);color=TEAL if r['arm']=='AGENT_FROZEN' else '#a8b3bd'
            mean=float(np.mean(values)) if len(values) else float(r['mean_rmse']);sd=float(np.std(values,ddof=1)) if len(values)>1 else float(r['sd_rmse']) if r['sd_rmse'] else None
            ax.errorbar(mean,y,xerr=sd,fmt='o' if len(values) else 'D',mfc=color if len(values) else 'white',mec=color,color=color,ms=3.5,capsize=1.5,lw=.7)
            if len(values):ax.scatter(values,y+np.linspace(-.12,.12,len(values)),s=4,color=color,alpha=.65)
        ax.set_yticks(range(len(arms)));ax.set_yticklabels([DISPLAY.get(a,a)+(' *' if not any(v['arm']==a and v['task']==task for v in per) else '') for a in arms]);ax.invert_yaxis();ax.set_title(task,loc='left');ax.set_xlabel('OUTER RMSE ('+sr[0]['unit']+')');clean(ax);label(ax,letter)
    fig.text(.18,.025,'Full Agent highlighted. Dots: available fold values; whiskers: sample SD.\n* Hollow diamonds: source-reported aggregate only; fold uncertainty unavailable. Historical catalogues/costs differ.',fontsize=6)
    save(fig,'Fig2_Six_Task_Performance','Fig. 2 | Task-specific predictive performance and its boundaries. a–f Archived methods for the three Corn instruments, Tecator, Melamine and OSSL, respectively. The frozen Full Agent is highlighted; all reported methods and negative comparisons are retained. Means and sample SD are calculated from available fold rows (five folds except four Melamine leave-recipe units). Individual points show those folds. Hollow diamonds (*) are source-reported ML/DL aggregates without supplied fold rows; no zero SD is imputed. Tasks retain native units and are not averaged together. Historical model catalogues, budgets and releases differ; these descriptive results are not an equal-cost superiority test.',['paper:tables/fig1_per_fold.csv','paper:tables/fig1_task_summary.csv'])
    ab=table('fixed','THREE_ARM_PAIRED.csv');fig,axs=plt.subplots(1,2,figsize=(7.2,3.2));fig.subplots_adjust(left=.10,right=.98,bottom=.27,top=.86,wspace=.42)
    for ax,prefix,title,letter in zip(axs,['tec','ossl'],['Tecator','OSSL'],'ab'):
        rr=[r for r in ab if r['cell'].startswith(prefix)]
        for i,r in enumerate(rr):ax.plot(range(3),[float(r[c]) for c in ['full_outer_RMSE','no_feedback_outer_RMSE','fixed_outer_RMSE']],'-o',label='Fold '+r['fold'],color=[TEAL,PURPLE,ORANGE][i],lw=1,ms=3)
        ax.set_xticks(range(3));ax.set_xticklabels(['Full Agent','No feedback','Fixed quota']);ax.set_ylabel('OUTER RMSE ('+rr[0]['unit']+')');ax.set_title(title+' · paired cells',loc='left');ax.legend(loc='upper left',bbox_to_anchor=(0,-.23),ncol=3);clean(ax);label(ax,letter)
    save(fig,'Fig3_Paired_Ablations','Fig. 3 | Paired mechanism ablations show task-dependent effects. a Two Tecator folds. b Three OSSL folds. Lines connect the same frozen evaluation unit across Full Agent, no-feedback Agent and fixed-quota Agent (five units total per ablation). No folds are synthesized from aggregate baselines. Each point is one observed score, not a mean; error bars are therefore not applicable. These selected development folds do not establish population-wide significance or universal gains. Realized candidate and fit counts differ and are retained in source data.',['fixed:THREE_ARM_PAIRED.csv'])
    curves=table('paper','tables/fig3_budget_curves.csv');cost=table('paper','tables/fig4_cost_vs_performance.csv')
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.6));fig.subplots_adjust(left=.12,right=.98,bottom=.17,top=.94,wspace=.4,hspace=.62)
    for ax,ds,title,letter in zip(axs[0],['TECATOR_NIT_215','OSSL_VISNIR_CLAY_ICRAF_V12'],['Tecator','OSSL'],'ab'):
        rr=[r for r in curves if r['dataset']==ds and 'nofb' not in r['run_id']]
        for i,rid in enumerate(dict.fromkeys(r['run_id'] for r in rr)):
            r=sorted([r for r in rr if r['run_id']==rid],key=lambda x:int(x['k']));ys=[float(v['best_inner_rmse']) for v in r]
            assert all(y<=x+1e-10 for x,y in zip(ys,ys[1:]))
            ax.step([int(v['k']) for v in r],ys,where='post',label='f'+r[0]['fold'],color=[TEAL,PURPLE,ORANGE,NAVY,GREY][i],lw=.9)
        ax.set_xlabel('Completed candidates');ax.set_ylabel('Best measured INNER RMSE');ax.set_title(title+' · Full Agent',loc='left');ax.legend(ncol=5,loc='upper right',fontsize=5.5);ax.set_xticks([1,8,16,24]);clean(ax);label(ax,letter)
    ax=axs[1,0];groups=list(dict.fromkeys(r['dataset'] for r in cost if 'nofb' not in r['run_id']))
    for i,g in enumerate(groups):
        r=[v for v in cost if v['dataset']==g and 'nofb' not in v['run_id'] and v['wall_s'] not in ('','UNKNOWN')];values=np.array([float(v['wall_s']) for v in r]);ax.errorbar(i,values.mean(),yerr=values.std(ddof=1) if len(values)>1 else None,fmt='o',color=TEAL,capsize=2,ms=3);ax.scatter(i+np.linspace(-.09,.09,len(values)),values,s=5,color=GREY)
    ax.set_xticks(range(len(groups)));ax.set_xticklabels(['M5','MP5','MP6','Tecator','Melamine','OSSL']);ax.set_ylabel('Recorded wall time (s)');ax.set_title('Full Agent · observed cost',loc='left');clean(ax);label(ax,'c')
    ax=axs[1,1]
    for method,color,marker in [('Full',TEAL,'o'),('No feedback',PURPLE,'s')]:
        r=[v for v in cost if ('nofb' in v['run_id'])==(method=='No feedback') and v['llm_calls'] not in ('','UNKNOWN')];ax.scatter([float(v['llm_calls']) for v in r],[float(v['fits']) for v in r],s=13,color=color,marker=marker,alpha=.65,label=method)
    ax.set_xlabel('Recorded LLM transports');ax.set_ylabel('INNER estimator fits');ax.set_title('Measured resource use',loc='left');ax.legend(loc='upper left',bbox_to_anchor=(0,-.28),ncol=2);clean(ax);label(ax,'d')
    save(fig,'Fig4_Search_and_Cost','Fig. 4 | Search progress and observable resource use. a,b All five frozen Full-Agent INNER convergence curves for Tecator and OSSL; no future candidate interpolation. c Full-Agent wall time, with individual fold values and mean ± sample SD for each task (n=5, except Melamine n=4). d All 34 archived Full/no-feedback runs with recorded transport and fit counts; coincident points overlap. Transport counts are not authenticated provider calls. Tokens and fees remain UNKNOWN; wall-time scopes and concurrency follow the source receipts and are not CPU-time measurements. Other task curves remain in the supplementary archive exports.',['paper:tables/fig3_budget_curves.csv','paper:tables/fig4_cost_vs_performance.csv'])
    ds=table('paper','tables/agent_decisions.csv');accepted=next(r for r in archived_catalog() if r['state']=='COMPLETE');live=view(archived_path(accepted['archive_id']),True)
    fig,axs=plt.subplots(1,3,figsize=(7.2,3.3));fig.subplots_adjust(left=.08,right=.98,bottom=.28,top=.84,wspace=.5)
    for ax,rid,title,letter in zip(axs[:2],['frz_tec_f1','ossl_f0_comb_001'],['Tecator f1','OSSL f0'],'ab'):
        rr=sorted([r for r in ds if r['run_id']==rid],key=lambda r:int(r['decision']));k=0
        for i,r in enumerate(rr):
            proposed=int(r['plan_budget'] or 0);actual=int(r['n_executed']);ax.barh(i,proposed,left=k,height=.55,facecolor='white',edgecolor=PURPLE,lw=.8);ax.barh(i,actual,left=k,height=.3,color=TEAL);k+=actual
        ax.set_yticks(range(len(rr)));ax.set_yticklabels(['D'+r['decision'] for r in rr]);ax.invert_yaxis();ax.set_xlabel('Candidate positions');ax.set_title(title,loc='left');ax.set_xlim(0,max(24,k+1));clean(ax);label(ax,letter)
    ax=axs[2]
    for i,p in enumerate(live['plans']):
        count=p['decision']['plan']['budget']['candidate_count'];ax.barh(i,count,left=p['at_completed'],height=.55,facecolor='white',edgecolor=PURPLE,lw=.8);ax.barh(i,len(p['executed_candidates']),left=p['at_completed'],height=.3,color=TEAL)
    ax.set_yticks([0,1]);ax.set_yticklabels(['D0','D1']);ax.invert_yaxis();ax.set_xlim(0,8);ax.set_xlabel('Candidate positions');ax.set_title('Server LIVE acceptance',loc='left');clean(ax);label(ax,'c')
    fig.legend([Line2D([],[],color=PURPLE,lw=2),Line2D([],[],color=TEAL,lw=3)],['Proposed batch (outline)','Actually evaluated (fill)'],loc='lower center',bbox_to_anchor=(.52,.05),ncol=2,fontsize=6)
    save(fig,'Fig5_Real_Decisions_and_Evidence','Fig. 5 | Scientific plans are not equivalent to executed experiments. a,b Ordered archived decision batches for Tecator f1 and OSSL f0. Outlines show proposed batch sizes and fills show measured executions; x starts at the number of already executed candidates, not invented clock times. RAW is linked by exact request identity and hash where supplied; CSV reasons are otherwise labelled summaries. c The actual server acceptance: the first plan led to four candidates and 12 INNER fits; the second proposed a local SVR batch but executed zero candidates after the operator cap. One final refit was recorded separately. No unexecuted RMSE is plotted.',['paper:tables/agent_decisions.csv','fixed:TRACE_INDEX.json','server:LIVE_RUN/'+accepted['run_id']+'/native/search_events.jsonl'])
    if screenshot:
        from PIL import Image
        p=Path(screenshot);image=np.asarray(Image.open(p).convert('RGB'))
        image_height=7.2*.88*image.shape[0]/image.shape[1]
        figure_height=(image_height+1.2)*1.14/.88
        fig,axs=plt.subplots(2,1,figsize=(7.2,figure_height),gridspec_kw={'height_ratios':[image_height,1.2]});fig.subplots_adjust(left=.10,right=.98,bottom=.08,top=.96,hspace=.28)
        axs[0].imshow(image,aspect='equal');axs[0].set_axis_off();label(axs[0],'a')
        ax=axs[1];r=live['records'];x=np.arange(len(r));ax.bar(x,[v['inner_metrics']['RMSE'] for v in r],color=[GREY,TEAL,GREY,GREY],width=.55);ax.set_xticks(x);ax.set_xticklabels([v['candidate']['model'] for v in r]);ax.set_ylabel('Measured INNER RMSE');ax.set_title('Actual server run · four executed candidates',loc='left');clean(ax);label(ax,'b')
        save(fig,'Fig6_Web_Workbench_and_Server_Trace','Fig. 6 | A running evidence-first research workbench. a Actual browser capture of this Web V1.1 build, displaying a read-only replay of the accepted server LIVE run. The capture is not a new V1.1 provider acceptance or a fabricated UI mock-up. It is scaled uniformly, with no scientific content retouched; original pixels and screenshot provenance are supplied. b The four measured candidate RMSE values from that same server run (n=171 development samples, pooled INNER3). They are configuration-specific, not family-wide comparisons. Two LLM transports, 12 INNER fits and one final refit were recorded. The second local SVR plan remained unexecuted. No new historical fitting or final holdout scoring occurred.',['screenshots/'+p.name,'server:LIVE_RUN/'+accepted['run_id']+'/REPORT.json'])
        write(out/'SCREENSHOT_BINDING.json',dict(file=p.name,sha256=sha(p),width=image.shape[1],height=image.shape[0],source='ACTUAL_RUNNING_BROWSER_WEB_V11;SERVER_V1_ACCEPTANCE_REPLAY',retouch='NONE;UNIFORM_SCALING_ONLY'))
    write(out/'FIGURE_INDEX_V11.json',dict(archives={k:dict(name=v,sha256=sha(REF/v)) for k,v in FILES.items()},figures=index,
        quantitative_source_rows=dict(per_fold=len(per),summary=len(summary),paired=len(ab),curves=len(curves),cost=len(cost)),
        exclusions='None from comparison/ablation tables. Fig4 shows two declared representative search tasks; other task curves remain in V1 exports. Unknown costs omitted only from their coordinate.',new_fits=0,new_llm_calls=0))
    (out/'CAPTIONS_V11.md').write_text('\n\n'.join(captions),encoding='utf-8')
    for a,n in [('paper','tables/fig1_per_fold.csv'),('paper','tables/fig1_task_summary.csv'),('fixed','THREE_ARM_PAIRED.csv'),('paper','tables/fig3_budget_curves.csv'),('paper','tables/fig4_cost_vs_performance.csv'),('paper','tables/agent_decisions.csv')]:
        (out/('source_'+a+'_'+n.split('/')[-1])).write_bytes(raw(a,n))
    return dict(figures=len(index),new_fits=0,new_llm_calls=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(ROOT/'paper_figures'));p.add_argument('--screenshot');a=p.parse_args();print(generate(a.out,a.screenshot))
