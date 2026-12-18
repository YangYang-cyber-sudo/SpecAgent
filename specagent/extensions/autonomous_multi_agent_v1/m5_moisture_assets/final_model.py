"""Training-side final candidate with V2 preprocessing and estimators."""
import warnings
import numpy as np
from scipy.signal import savgol_filter,detrend
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.svm import SVR

class MoistureCandidate:
 def __init__(self,candidate):self.candidate=candidate
 def _preprocess(self,x,training=False):
  a=np.asarray(x,dtype=float).copy()
  if a.ndim!=2 or a.shape[1]!=700 or not np.isfinite(a).all():raise ValueError('SPECTRUM_INVALID')
  name=self.candidate['prep']
  if name in ('SG0','SG1','SG1_SNV'):a=savgol_filter(a,11,2,deriv=0 if name=='SG0' else 1,delta=2.,axis=1)
  if name in ('SNV','SG1_SNV'):
   s=a.std(axis=1,ddof=1,keepdims=True)
   if np.any(s<=1e-12):raise ValueError('CONSTANT_SPECTRUM')
   a=(a-a.mean(axis=1,keepdims=True))/s
  if name=='DETREND':a=detrend(a,axis=1,type='linear')
  if name=='MSC':
   if training:self.msc_reference=a.mean(axis=0)
   ref=self.msc_reference;center=ref-ref.mean();den=float(center@center)
   if den<1e-20:raise ValueError('MSC_REFERENCE_DEGENERATE')
   slope=((a-a.mean(axis=1,keepdims=True))@center)/den
   if np.any(np.abs(slope)<1e-12):raise ValueError('MSC_SLOPE_DEGENERATE')
   a=(a-(a.mean(axis=1)-slope*ref.mean())[:,None])/slope[:,None]
  return a
 def fit(self,x,y):
  if hasattr(self,'estimator'):raise ValueError('REFIT_FORBIDDEN')
  a=self._preprocess(x,training=True);self.x_scaler=StandardScaler().fit(a);a=self.x_scaler.transform(a)
  self.y_scaler=StandardScaler().fit(np.asarray(y)[:,None]);v=self.y_scaler.transform(np.asarray(y)[:,None]).ravel();p=self.candidate['params'];m=self.candidate['model']
  if m=='PLSR':self.estimator=PLSRegression(n_components=p['n_components'],scale=False,max_iter=500,tol=1e-6)
  elif m=='RIDGE':self.estimator=Ridge(alpha=p['alpha'])
  elif m=='SVR_RBF':self.estimator=SVR(C=p['C'],gamma=p['gamma'],epsilon=p['epsilon'])
  else:raise ValueError('MODEL_INVALID')
  with warnings.catch_warnings(record=True) as captured:
   warnings.simplefilter('always');self.estimator.fit(a,v)
  self.fit_warnings=[{'category':w.category.__name__,'message':str(w.message)} for w in captured]
  self.effective_n_components=len(self.estimator.n_iter_) if m=='PLSR' else None
  return self
 def predict(self,x):
  a=self.x_scaler.transform(self._preprocess(x));p=self.y_scaler.inverse_transform(np.asarray(self.estimator.predict(a)).reshape(-1,1)).ravel()
  if not np.isfinite(p).all():raise ValueError('NONFINITE_PREDICTION')
  return p
