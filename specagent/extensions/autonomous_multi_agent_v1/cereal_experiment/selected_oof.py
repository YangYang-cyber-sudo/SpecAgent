"""Select each outer model using only its recorded inner-CV scores."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,precision_score,recall_score,confusion_matrix,roc_curve,precision_recall_curve
from .analysis import scores

def create(root):
 root=Path(root);choices=json.loads((root/'choices.json').read_text(encoding='utf8'));df=pd.read_csv(root/'predictions.csv');parts=[]
 for rep,fold in sorted({(x['repeat'],x['fold']) for x in choices}):
  options=[x for x in choices if x['repeat']==rep and x['fold']==fold]
  if len(options)!=3 or any(not np.isfinite(x['inner_score']) for x in options):raise ValueError('INNER_SELECTION_INCOMPLETE')
  selected=sorted(options,key=lambda x:(-x['inner_score'],x['model']))[0]['model']
  part=df[(df.repeat==rep)&(df.fold==fold)&(df.model==selected)].copy()
  if part.empty:raise ValueError('SELECTED_PREDICTIONS_MISSING')
  part['selected_model']=selected;parts.append(part)
 oof=pd.concat(parts,ignore_index=True);oof.to_csv(root/'classifier_selected_oof.csv',index=False)
 metrics=[]
 for rep,part in oof.groupby('repeat'):
  if len(part)!=468 or part.row_index.nunique()!=468:raise ValueError('OOF_REPEAT_MEMBERSHIP_INVALID')
  # Scores from different fold-specific models have incomparable scales.
  fold_scores=[scores(p,'classification') for _,p in part.groupby('fold')]
  row={'repeat':int(rep),'Accuracy':float(accuracy_score(part.y_true,part.y_pred)),'Balanced_accuracy':float(balanced_accuracy_score(part.y_true,part.y_pred)),'Macro_F1':float(f1_score(part.y_true,part.y_pred,average='macro')),'ROC_AUC_OVR_macro_fold_mean':float(np.mean([x['ROC_AUC_OVR_macro'] for x in fold_scores])),'Macro_AP_fold_mean':float(np.mean([x['Macro_AP'] for x in fold_scores]))}
  for c in ('barley','maize','wheat'):
   row[c+'_precision']=float(precision_score(part.y_true,part.y_pred,labels=[c],average='macro',zero_division=0));row[c+'_recall']=float(recall_score(part.y_true,part.y_pred,labels=[c],average='macro',zero_division=0))
  metrics.append(row)
 (root/'classifier_selected_metrics.json').write_text(json.dumps({'scope':'REPEATED_GROUP_AWARE_DEVELOPMENT_OOF_NOT_CROSS_SOURCE','per_repeat':metrics,'selection':'PER_OUTER_FOLD_INNER_CV_ONLY'},indent=2)+'\n',encoding='utf8')
 # The first repeat is a complete OOF view, not five independent samples.
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 part=oof[oof.repeat==0];labels=['barley','maize','wheat'];folder=root/'figures';folder.mkdir(exist_ok=True)
 cm=confusion_matrix(part.y_true,part.y_pred,labels=labels);plt.figure();plt.imshow(cm,cmap='Blues');plt.xticks(range(3),labels);plt.yticks(range(3),labels);plt.colorbar();plt.xlabel('Predicted');plt.ylabel('Reference');plt.tight_layout()
 for ext in ('png','svg'):plt.savefig(folder/('selected_confusion.'+ext),dpi=300)
 plt.close();pd.DataFrame(cm,index=labels,columns=labels).rename_axis('reference').to_csv(folder/'selected_confusion.csv')
 for kind in ('ROC','PR'):
  rows=[];plt.figure();curve_part=part[part.fold==0]
  for c in labels:
   truth=(curve_part.y_true==c).astype(int);value=curve_part['score_'+c]
   if kind=='ROC':x,y,_=roc_curve(truth,value);xlabel,ylabel='False positive rate','True positive rate'
   else:y,x,_=precision_recall_curve(truth,value);xlabel,ylabel='Recall','Precision'
   plt.plot(x,y,label=c);rows.extend({'class':c,'x':float(a),'y':float(b)} for a,b in zip(x,y))
  plt.xlabel(xlabel);plt.ylabel(ylabel);plt.legend();plt.title('Development OOF: repeat 0, fold 0');plt.tight_layout()
  for ext in ('png','svg'):plt.savefig(folder/('selected_'+kind+'.'+ext),dpi=300)
  plt.close();pd.DataFrame(rows).to_csv(folder/('selected_'+kind+'.csv'),index=False)
 return metrics
