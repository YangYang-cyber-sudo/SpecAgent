"""All learned transformations fit on the supplied training rows only."""
import copy
import numpy as np
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,Matern,WhiteKernel
from .common import Blocked,digest
from .space import Domain


def axis_contract(axis,channel_ids,axis_channel_ids,segments=None):
    axis=np.asarray(axis,float)
    if axis.ndim!=1 or len(axis)<5 or not np.isfinite(axis).all() or len(channel_ids)!=len(axis) or list(channel_ids)!=list(axis_channel_ids) or len(set(channel_ids))!=len(axis): raise Blocked('AXIS_CHANNEL_CORRESPONDENCE')
    delta=np.diff(axis)
    if not (np.all(delta>0) or np.all(delta<0)): raise Blocked('AXIS_NOT_STRICTLY_MONOTONE')
    if segments is not None:
        if type(segments) not in (list,tuple) or not segments: raise Blocked('AXIS_SEGMENT_PARTITION')
        cursor=0;parts=[]
        for segment in segments:
            if type(segment) not in (list,tuple) or len(segment)!=2 or any(type(v) is not int for v in segment): raise Blocked('AXIS_SEGMENT_PARTITION')
            a,b=segment
            if a!=cursor or b-a<5 or b>len(axis): raise Blocked('AXIS_SEGMENT_PARTITION')
            parts.append(axis_contract(axis[a:b],channel_ids[a:b],axis_channel_ids[a:b]))
            cursor=b
        if cursor!=len(axis): raise Blocked('AXIS_SEGMENT_PARTITION')
        # Each segment carries its own physical spacing and coupled column order.
        order=list(range(len(parts))) if delta[0]>0 else list(reversed(range(len(parts))))
        columns=[];normalized=[];start=0
        for i in order:
            a,b=segments[i];columns.extend(a+j for j in parts[i]['column_order'])
            normalized.append(dict(start=start,stop=start+b-a,delta=parts[i]['delta']))
            start+=b-a
        return dict(version='PHYSICAL_SEGMENTED_ASCENDING_COUPLED_V1',
            original_axis_sha256=digest(axis.tolist()),original_orientation='ASCENDING' if delta[0]>0 else 'DESCENDING',
            column_order=columns,normalized_axis_sha256=digest(axis[columns].tolist()),
            channel_ids=[channel_ids[i] for i in columns],segments=[list(s) for s in segments],normalized_segments=normalized)
    # Validate original points against endpoint grid; never replace the axis.
    if not np.allclose(axis,np.linspace(axis[0],axis[-1],len(axis)),rtol=0,atol=5.1e-5): raise Blocked('NONUNIFORM_AXIS')
    order=np.arange(len(axis)) if delta[0]>0 else np.arange(len(axis)-1,-1,-1)
    return dict(version='PHYSICAL_ASCENDING_COUPLED_V1',original_axis_sha256=digest(axis.tolist()),
        original_orientation='ASCENDING' if delta[0]>0 else 'DESCENDING',column_order=order.tolist(),
        normalized_axis_sha256=digest(axis[order].tolist()),delta=float(abs(axis[-1]-axis[0])/(len(axis)-1)),
        channel_ids=[channel_ids[i] for i in order])


class SpectralRegressor:
    def __init__(self,candidate,axis,channel_ids,segments=None):
        self.candidate=copy.deepcopy(candidate); self.axis=np.asarray(axis,float).copy(); self.channel_ids=tuple(channel_ids)
        self.orientation=axis_contract(self.axis,self.channel_ids,self.channel_ids,segments)

    def _prep(self,X,fit=False):
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=len(self.axis) or not np.isfinite(X).all(): raise Blocked('SPECTRA_SHAPE_OR_NONFINITE')
        X=X[:,self.orientation['column_order']].copy()
        name=self.candidate['preprocessing']; sg=self.candidate['sg']
        def snv(A):
            sd=np.std(A,axis=1,ddof=1)
            if np.any(sd<=1e-12): raise Blocked('SNV_ZERO_VARIANCE')
            return (A-A.mean(axis=1,keepdims=True))/sd[:,None]
        def derivative(A,d):
            if 'normalized_segments' in self.orientation:
                out=[]
                for part in self.orientation['normalized_segments']:
                    a,b=part['start'],part['stop']
                    if sg['window']>b-a: raise Blocked('SG_WINDOW_CROSSES_SEGMENT')
                    out.append(savgol_filter(A[:,a:b],sg['window'],sg['polyorder'],deriv=d,delta=part['delta'],axis=1,mode='interp'))
                return np.concatenate(out,axis=1)
            return savgol_filter(A,sg['window'],sg['polyorder'],deriv=d,delta=self.orientation['delta'],axis=1,mode='interp')
        if name=='RAW': return X
        if name=='SNV': return snv(X)
        if name=='MSC_CENTERED_V1':
            if fit: self.msc_reference=X.mean(axis=0)
            ref=self.msc_reference-self.msc_reference.mean(); den=float(ref@ref)
            if den<=1e-20: raise Blocked('MSC_DEGENERATE_REFERENCE')
            slopes=(X-X.mean(axis=1,keepdims=True)).dot(ref)/den
            if np.any(abs(slopes)<=1e-12): raise Blocked('MSC_ZERO_SLOPE')
            intercept=X.mean(axis=1)-slopes*self.msc_reference.mean()
            return (X-intercept[:,None])/slopes[:,None]
        if name=='SG0': return derivative(X,0)
        if name=='SG1_SNV': return snv(derivative(X,1))
        if name=='SNV_SG1': return derivative(snv(X),1)
        raise Blocked('PREPROCESSOR_NOT_REGISTERED')

    def fit(self,X,y,training_ids,budget=None,*,svr_max_iter=200000):
        if type(svr_max_iter) is not int or svr_max_iter not in (200000,500000,1000000): raise Blocked('UNREGISTERED_SVR_ITERATION_LIMIT')
        X,y=np.asarray(X,float),np.asarray(y,float).ravel()
        if len(y)!=len(X) or len(training_ids)!=len(y) or len(set(training_ids))!=len(y) or not np.isfinite(y).all(): raise Blocked('TRAIN_INPUT')
        Domain(X.shape[1],len(X)).validate(self.candidate)
        if self.candidate['model']=='GPR' and len(X)>1000: raise Blocked('GPR_TRAIN_SIZE_NO_SUBSAMPLING')
        self.training_ids=list(training_ids); self.transform_fits=[]
        def transform(name):
            if budget is not None: budget.before_transform(name)
            self.transform_fits.append(name)
        if self.candidate['preprocessing']=='MSC_CENTERED_V1': transform('MSC_REFERENCE')
        A=self._prep(X,fit=True)
        self.x_scaler=StandardScaler(); transform('X_STANDARD_SCALER'); A=self.x_scaler.fit_transform(A)
        self.pca=None
        if self.candidate['feature']['kind']=='PCA':
            self.pca=PCA(n_components=self.candidate['feature']['n_components'],svd_solver='full',whiten=False)
            transform('PCA'); A=self.pca.fit_transform(A)
        self.y_scaler=StandardScaler(); transform('Y_STANDARD_SCALER'); Y=self.y_scaler.fit_transform(y[:,None]).ravel()
        p=self.candidate['params']; n_features=A.shape[1]; model=self.candidate['model']
        if model=='SVR_RBF':
            self.model=SVR(kernel='rbf',C=p['C'],gamma=p['gamma_factor']/n_features,epsilon=p['epsilon'],tol=1e-5,max_iter=svr_max_iter,cache_size=128)
            self.effective=dict(C=p['C'],gamma=p['gamma_factor']/n_features,epsilon=p['epsilon'])
        elif model=='KRR_RBF':
            self.model=KernelRidge(kernel='rbf',alpha=p['alpha'],gamma=p['gamma_factor']/n_features)
            self.effective=dict(alpha=p['alpha'],gamma=p['gamma_factor']/n_features)
        else:
            length=p['length_factor']*np.sqrt(n_features)
            k=RBF(length,length_scale_bounds='fixed') if p['kernel']=='RBF' else Matern(length,length_scale_bounds='fixed',nu=1.5)
            k=ConstantKernel(p['signal_variance'],constant_value_bounds='fixed')*k+WhiteKernel(p['noise_variance'],noise_level_bounds='fixed')
            self.model=GaussianProcessRegressor(kernel=k,optimizer=None,n_restarts_optimizer=0,normalize_y=False,alpha=1e-10,copy_X_train=True)
            self.effective=dict(length_scale=float(length),signal_variance=p['signal_variance'],noise_variance=p['noise_variance'],kernel=p['kernel'],optimizer=None,restarts=0)
        if budget is not None: budget.before_model(self)
        self.model.fit(A,Y)
        if model=='SVR_RBF' and self.model.fit_status_==1: raise SVRNotConverged('SVR_NOT_CONVERGED')
        if model=='SVR_RBF' and self.model.fit_status_!=0: raise Blocked('SVR_UNKNOWN_FIT_STATUS')
        return self

    def features(self,X):
        A=self.x_scaler.transform(self._prep(X))
        return self.pca.transform(A) if self.pca is not None else A

    def predict(self,X):
        p=np.asarray(self.model.predict(self.features(X)),float).ravel()
        result=self.y_scaler.inverse_transform(p[:,None]).ravel()
        if not np.isfinite(result).all(): raise Blocked('NONFINITE_MODEL_PREDICTION')
        return result

    def metadata(self):
        return dict(training_ids=self.training_ids,candidate=self.candidate,orientation=self.orientation,effective=self.effective,
            transform_fits=self.transform_fits,x_scaler_mean=self.x_scaler.mean_.tolist(),x_scaler_scale=self.x_scaler.scale_.tolist(),
            y_mean=float(self.y_scaler.mean_[0]),y_scale=float(self.y_scaler.scale_[0]),
            pca_components_sha256=digest(self.pca.components_.tolist()) if self.pca is not None else None,
            msc_reference_sha256=digest(self.msc_reference.tolist()) if hasattr(self,'msc_reference') else None,
            solver=dict(max_iter=self.model.max_iter,tol=self.model.tol,fit_status=int(self.model.fit_status_),n_iter=int(self.model.n_iter_)) if self.candidate['model']=='SVR_RBF' else None)


class SVRNotConverged(Blocked):
    """Only this explicit post-fit solver status permits final-refit recovery."""
