import copy
import time
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.decomposition import PCA
from specagent_rigor.core import RigorBlocked


class PCR:
    def __init__(self,params):
        self.pca=PCA(n_components=params["n_components"],svd_solver="full",whiten=False)
        self.regressor=Ridge(alpha=params["alpha"],fit_intercept=True,solver="svd")
    def fit(self,X,y):
        if self.pca.n_components>=min(X.shape):raise RigorBlocked("PCR_COMPONENTS_INFEASIBLE")
        self.regressor.fit(self.pca.fit_transform(X),y);return self
    def predict(self,X):return self.regressor.predict(self.pca.transform(X))


def classical(candidate):
    family,p=candidate["family"],candidate["params"]
    # Reuse genuine approved constructors; only freeze solver/resource defaults explicitly.
    if family in {"PLSR","RIDGE","SVR_RBF"}:
        from specbench.chem.models import build_model
        model=build_model(family,p,pls_scaling_mode="internal" if family=="PLSR" and p["scale"] else "none_centered" if family=="PLSR" else None,
                          x_scaler=None if family=="PLSR" else "standard")
    if family=="PLSR":
        return model.set_params(max_iter=500,tol=1e-6,copy=True)
    if family=="RIDGE":return model.set_params(fit_intercept=True,solver="svd")
    if family=="SVR_RBF":return model.set_params(tol=1e-3,cache_size=128,max_iter=100000)
    if family=="PCR":return PCR(p)
    raise RigorBlocked("NOT_CLASSICAL_FAMILY")


def torch_network(params,seed):
    import torch
    from torch import nn
    torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    w,k=params["width"],params["kernel"]
    net=nn.Sequential(nn.Conv1d(1,w,k,padding=k//2),nn.ReLU(),nn.Conv1d(w,2*w,k,padding=k//2),nn.ReLU(),
        nn.AdaptiveAvgPool1d(4),nn.Flatten(),nn.Linear(8*w,16),nn.ReLU(),nn.Dropout(.2),nn.Linear(16,1))
    return net


class CNN:
    def __init__(self,params,seed):
        self.params,self.seed=params,seed;self.net=torch_network(params,seed);self.trace=[]
        self.epochs=0;self.best_epoch=None
    def fit(self,X,y,*,settings,epochs=None,early_X=None,early_y=None,boundary=lambda:None):
        import torch
        if (early_X is None)!=(early_y is None):raise RigorBlocked("EARLY_STOP_PAIR_MISSING")
        if epochs is None and early_X is None:raise RigorBlocked("CNN_EPOCH_POLICY_MISSING")
        tx=torch.tensor(np.asarray(X,np.float32))[:,None,:];ty=torch.tensor(np.asarray(y,np.float32))[:,None]
        vx=None if early_X is None else torch.tensor(np.asarray(early_X,np.float32))[:,None,:]
        vy=None if early_y is None else torch.tensor(np.asarray(early_y,np.float32))[:,None]
        optim=torch.optim.AdamW(self.net.parameters(),lr=settings["learning_rate"],weight_decay=self.params["weight_decay"])
        loss_fn=torch.nn.MSELoss();generator=torch.Generator().manual_seed(self.seed)
        best=float("inf");state=None;stale=0
        for epoch in range(1,(epochs or settings["max_epochs"])+1):
            boundary();self.net.train();order=torch.randperm(len(tx),generator=generator)
            for start in range(0,len(tx),settings["batch_size"]):
                idx=order[start:start+settings["batch_size"]];optim.zero_grad()
                loss=loss_fn(self.net(tx[idx]),ty[idx])
                if not torch.isfinite(loss):raise RigorBlocked("CNN_NONFINITE_LOSS")
                loss.backward();torch.nn.utils.clip_grad_norm_(self.net.parameters(),settings["gradient_clip_norm"]);optim.step()
            self.net.eval()
            with torch.no_grad():
                training=float(loss_fn(self.net(tx),ty));validation=float(loss_fn(self.net(vx),vy)) if vx is not None else None
            self.trace.append(dict(epoch=epoch,normalized_training_MSE=training,early_stop_MSE=validation))
            self.epochs=epoch
            if vx is not None:
                if validation<best-settings["min_delta"]:
                    best=validation;self.best_epoch=epoch;state=copy.deepcopy(self.net.state_dict());stale=0
                else:stale+=1
                if stale>=settings["patience"]:break
        if state is not None:self.net.load_state_dict(state)
        self.net.eval();return self
    def predict(self,X):
        import torch
        self.net.eval()
        with torch.no_grad():return self.net(torch.tensor(np.asarray(X,np.float32))[:,None,:]).cpu().numpy().ravel()
    def state(self):return self.net.state_dict()
