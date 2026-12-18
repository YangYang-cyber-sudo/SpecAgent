import numpy as np
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from maize_v2 import preprocess as pp
METHODS=('AS_STORED','SG0','SNV','SG0_SNV','MSC','SG0_MSC','SG1')

class SpectralTransform(BaseEstimator,TransformerMixin):
 def __init__(self,method='AS_STORED'):self.method=method
 def fit(self,X,y=None):
  X=np.asarray(X,float)
  if X.ndim!=2 or X.shape[1]!=700 or not np.isfinite(X).all():raise ValueError('INPUT_SHAPE_OR_VALUES')
  if self.method not in METHODS:raise ValueError('UNKNOWN_PREPROCESSING')
  if self.method in ('MSC','SG0_MSC'):
   t=pp.sg(X)[0] if self.method=='SG0_MSC' else X
   self.reference_=np.mean(t,axis=0)
  return self
 def transform(self,X):
  X=np.asarray(X,float)
  if X.ndim!=2 or X.shape[1]!=700 or not np.isfinite(X).all():raise ValueError('INPUT_SHAPE_OR_VALUES')
  if self.method=='AS_STORED':return X.copy()
  if self.method=='SG1':return savgol_filter(X,11,3,deriv=1,axis=1,mode='interp')
  if self.method in ('SG0','SG0_SNV','SG0_MSC'):X=pp.sg(X)[0]
  if self.method in ('SNV','SG0_SNV'):X=pp.snv(X)[0]
  if self.method in ('MSC','SG0_MSC'):
   if not hasattr(self,'reference_'):raise ValueError('MSC_NOT_FITTED')
   X=pp.msc(X,self.reference_)[0]
  return X

